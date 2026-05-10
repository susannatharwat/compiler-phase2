"""
semantic_analyzer.py  –  Phase 2: Semantic Analyzer
=====================================================
Receives the token list from Phase-1 (scanner.py) and performs:

  1. Re-declaration check   – same variable declared twice
  2. Undeclared-variable     – variable used without declaration
  3. Type-mismatch           – wrong type assigned (e.g. string → int)
  4. Uninitialized-use       – variable read before any value is assigned
  5. Missing semicolon       – statement not terminated with ';'
  6. Arithmetic on strings   – cannot do math on string values

Grammar handled (matches the diagram):
    statement  →  declaration | assignment
    declaration→  DATA_TYPE IDENTIFIER [ '=' expr ] ';'
    assignment →  IDENTIFIER '=' expr ';'
    expr       →  value ( OPERATOR value )*
    value      →  NUMBER | STRING_LITERAL | 'true' | 'false' | IDENTIFIER
"""

from token_types import DATA_TYPES, KEYWORDS, OPERATORS


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: attach a line number to every token
# ─────────────────────────────────────────────────────────────────────────────

def attach_lines(tokens):
    """
    The scanner returns (value, type) pairs with no line info.
    We re-attach approximate line numbers by counting newlines in the
    original source — but since we only have the flat token list here,
    we use a simple heuristic: every time we see a ';' token we
    increment the line counter for the *next* token.
    Returns list of (value, type, line_number).
    """
    result = []
    line = 1
    for val, ttype in tokens:
        result.append((val, ttype, line))
        if val == ";":
            line += 1
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  SymbolTable
# ─────────────────────────────────────────────────────────────────────────────

class SymbolTable:
    """Maps variable names → declared data type."""

    def __init__(self):
        self._table: dict[str, str] = {}

    def declare(self, name: str, dtype: str):
        self._table[name] = dtype

    def lookup(self, name: str):
        return self._table.get(name)          # None if not found

    def is_declared(self, name: str) -> bool:
        return name in self._table

    def get_all(self) -> dict:
        return dict(self._table)


# ─────────────────────────────────────────────────────────────────────────────
#  SemanticAnalyzer
# ─────────────────────────────────────────────────────────────────────────────

class SemanticAnalyzer:

    def __init__(self, tokens):
        # Attach line numbers before we start
        self._tokens = attach_lines(tokens)
        self._pos = 0

        self.symbol_table = SymbolTable()
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self._initialized: set[str] = set()   # variables that have been assigned

    # ── token navigation ──────────────────────────────────────────────────────

    def _current(self):
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _peek(self, offset=1):
        idx = self._pos + offset
        if idx < len(self._tokens):
            return self._tokens[idx]
        return None

    def _advance(self):
        tok = self._current()
        self._pos += 1
        return tok

    # ── error / warning helpers ───────────────────────────────────────────────

    def _err(self, msg: str, line: int = None):
        if line:
            self.errors.append(f"[Line {line}] Semantic Error: {msg}")
        else:
            self.errors.append(f"Semantic Error: {msg}")

    def _warn(self, msg: str, line: int = None):
        if line:
            self.warnings.append(f"[Line {line}] Warning: {msg}")
        else:
            self.warnings.append(f"Warning: {msg}")

    # ── type helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _literal_type(val: str, ttype: str):
        """Return the type string for a literal token, or None."""
        if ttype == "NUMBER":
            return "float" if "." in val else "int"
        if ttype == "STRING_LITERAL":
            return "string"
        if ttype == "CHAR_LITERAL":
            return "char"
        if val in ("true", "false"):
            return "bool"
        return None

    @staticmethod
    def _compatible(declared: str, rhs: str) -> bool:
        """
        Returns True when rhs can be assigned to a variable of type declared.
        Rules:
          • same type              → always ok
          • int   → float / double → ok  (widening)
          • int   → int            → ok
          • float → double         → ok  (widening)
          • float → int            → type-mismatch (narrowing)
          • char_literal only fits → char
          • string_literal only fits → string
        """
        if declared == rhs:
            return True
        # int literal widens into float or double
        if rhs == "int" and declared in ("float", "double"):
            return True
        # float literal widens into double
        if rhs == "float" and declared == "double":
            return True
        return False

    # ── recovery helper ───────────────────────────────────────────────────────

    def _skip_to_semicolon(self):
        """Consume tokens until (and including) the next ';'."""
        while self._current() and self._current()[0] != ";":
            self._advance()
        if self._current():
            self._advance()    # consume the ';' itself

    # ── expression parser ─────────────────────────────────────────────────────

    def _parse_value(self, line: int):
        """
        Parse a single value token and return its type string, or None on error.
        value → NUMBER | STRING_LITERAL | 'true' | 'false' | IDENTIFIER
        """
        tok = self._current()
        if tok is None:
            # end of input inside an expression — caller will handle
            return None

        val, ttype, tok_line = tok
        lit_type = self._literal_type(val, ttype)

        if lit_type is not None:
            self._advance()
            return lit_type

        if ttype == "IDENTIFIER":
            self._advance()
            if not self.symbol_table.is_declared(val):
                self._err(f"Use of undeclared variable '{val}'", tok_line)
                return None
            if val not in self._initialized:
                self._warn(f"Variable '{val}' used before being assigned a value", tok_line)
            return self.symbol_table.lookup(val)

        # Parenthesised sub-expression:  '(' expr ')'
        if val == "(" and ttype == "SYMBOL":
            self._advance()                        # consume '('
            inner_type = self._parse_expr(tok_line)
            tok2 = self._current()
            if tok2 and tok2[0] == ")":
                self._advance()                    # consume ')'
            else:
                got = tok2[0] if tok2 else "end of input"
                self._err(f"Expected ')' to close parenthesis, got '{got}'", tok_line)
            return inner_type

        # Unary minus  -value
        if val == "-" and ttype == "OPERATOR":
            self._advance()
            return self._parse_value(tok_line)

        # anything else is not a value
        return None

    # Operators that produce a boolean result regardless of operand types
    _COMPARISON_OPS = {"==", "!=", "<", ">", "<=", ">="}
    _LOGICAL_OPS    = {"&&", "||"}

    def _parse_expr(self, line: int):
        """
        Parse   value ( OPERATOR value )*
        Returns the resulting type, or None on error.
        '=' is NOT an expression operator; stop if we see it.
        Comparison / logical operators always return 'bool'.
        """
        result_type = self._parse_value(line)

        while True:
            tok = self._current()
            if tok is None:
                break
            val, ttype, _ = tok
            # stop on ';', ')', ',' or the assignment '='
            if ttype != "OPERATOR" or val == "=":
                break

            op = val
            self._advance()                        # consume operator
            rhs_type = self._parse_value(line)

            if result_type is None or rhs_type is None:
                result_type = None
                continue

            # Comparison / logical → bool
            if op in self._COMPARISON_OPS or op in self._LOGICAL_OPS:
                result_type = "bool"
                continue

            # String / char arithmetic check
            if result_type in ("string", "char") or rhs_type in ("string", "char"):
                self._err(
                    "Invalid operation: cannot use arithmetic operators on string values",
                    line
                )
                return None

            # int op float → float
            if {result_type, rhs_type} <= {"int", "float"}:
                if "float" in (result_type, rhs_type):
                    result_type = "float"
            # otherwise keep result_type (bool op bool, etc.)

        return result_type

    # ── statement parsers ─────────────────────────────────────────────────────

    def _parse_single_declarator(self, dtype: str, line: int):
        """
        Parse one  IDENTIFIER [ '=' expr ]  within a declaration.
        Returns False if no identifier found (caller should recover).
        """
        tok = self._current()
        if tok is None or tok[1] != "IDENTIFIER":
            got = tok[0] if tok else "end of input"
            self._err(f"Expected variable name after '{dtype}', got '{got}'", line)
            return False

        var_name, _, id_line = tok
        self._advance()                            # consume identifier

        # Re-declaration check
        if self.symbol_table.is_declared(var_name):
            self._err(f"Variable '{var_name}' has already been declared (re-declaration)", id_line)
        self.symbol_table.declare(var_name, dtype)

        # Optional initializer:  = expr
        if self._current() and self._current()[0] == "=":
            self._advance()                        # consume '='
            rhs_type = self._parse_expr(line)

            if rhs_type is not None:
                if not self._compatible(dtype, rhs_type):
                    self._err(
                        f"Type mismatch: cannot assign '{rhs_type}' to "
                        f"'{var_name}' which is declared as '{dtype}'",
                        id_line
                    )
            self._initialized.add(var_name)

        return True

    def _parse_declaration(self, dtype: str, line: int):
        """
        DATA_TYPE IDENTIFIER [ '=' expr ] ( ',' IDENTIFIER [ '=' expr ] )* ';'
        Called with DATA_TYPE already consumed.
        Supports:
            int x;
            int x = 5;
            int x, y, z;
            int x = 1, y = 2, z = 3;
        """
        if not self._parse_single_declarator(dtype, line):
            self._skip_to_semicolon()
            return

        # Handle additional comma-separated declarators
        while self._current() and self._current()[0] == ",":
            self._advance()                        # consume ','
            if not self._parse_single_declarator(dtype, line):
                self._skip_to_semicolon()
                return

        # Require ';'
        self._require_semicolon(line)

    def _parse_assignment(self, var_name: str, line: int):
        """
        IDENTIFIER '=' expr ';'
        Called with IDENTIFIER and '=' already consumed.
        """
        if not self.symbol_table.is_declared(var_name):
            self._err(f"Assignment to undeclared variable '{var_name}'", line)
            self._skip_to_semicolon()
            return

        declared_type = self.symbol_table.lookup(var_name)
        rhs_type = self._parse_expr(line)

        if rhs_type is not None and declared_type is not None:
            if not self._compatible(declared_type, rhs_type):
                self._err(
                    f"Type mismatch: cannot assign '{rhs_type}' to "
                    f"'{var_name}' which is declared as '{declared_type}'",
                    line
                )

        self._initialized.add(var_name)
        self._require_semicolon(line)

    def _require_semicolon(self, line: int):
        tok = self._current()
        if tok and tok[0] == ";":
            self._advance()
        else:
            got = tok[0] if tok else "end of input"
            self._err(f"Missing ';' at end of statement (found '{got}')", line)
            # do NOT skip — the offending token may be the start of the next statement

    # ── main loop ─────────────────────────────────────────────────────────────

    def analyze(self):
        """
        Walk the token stream statement by statement.
        Returns (errors, warnings, symbol_table_dict).
        """
        while self._pos < len(self._tokens):
            tok = self._current()
            if tok is None:
                break

            val, ttype, line = tok

            # ── declaration:  DATA_TYPE IDENTIFIER ...
            if ttype == "DATA_TYPE":
                self._advance()                    # consume DATA_TYPE
                self._parse_declaration(val, line)

            # ── assignment:  IDENTIFIER = ...
            elif (ttype == "IDENTIFIER"
                  and self._peek() is not None
                  and self._peek()[0] == "="):
                self._advance()                    # consume IDENTIFIER
                self._advance()                    # consume '='
                self._parse_assignment(val, line)

            # ── keywords (if / while / for / return …) — skip for now
            elif ttype == "KEYWORD":
                self._advance()

            # ── standalone semicolons, symbols, unknowns — just skip
            else:
                self._advance()

        return self.errors, self.warnings, self.symbol_table.get_all()


# ─────────────────────────────────────────────────────────────────────────────
#  Public convenience function  (called by app.py)
# ─────────────────────────────────────────────────────────────────────────────

def analyze(tokens):
    """
    Entry point called from the GUI.
    tokens : list of (value, type) tuples from scanner.scan()
    Returns a dict with keys: errors, warnings, symbol_table
    """
    analyzer = SemanticAnalyzer(tokens)
    errors, warnings, sym_table = analyzer.analyze()
    return {
        "errors": errors,
        "warnings": warnings,
        "symbol_table": sym_table,
    }