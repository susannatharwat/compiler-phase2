"""
ll1_parser.py  —  Phase 2: LL(1) Syntax (Grammar) Checker
==========================================================

Grammar  (your diagram, made explicit):
────────────────────────────────────────
  program     →  statement*  EOF
  statement   →  declaration
              |  assignment
  declaration →  DATA_TYPE IDENTIFIER [ '=' expr ] ';'
  assignment  →  IDENTIFIER '=' expr ';'
  expr        →  term  ( ('+' | '-')  term  )*
  term        →  factor ( ('*' | '/' | '%') factor )*
  factor      →  NUMBER
              |  STRING_LITERAL
              |  'true' | 'false'
              |  IDENTIFIER
              |  '(' expr ')'

LL(1) FIRST sets (one token of lookahead decides every choice):
  FIRST(statement)   = DATA_TYPES  ∪  {IDENTIFIER}
  FIRST(declaration) = DATA_TYPES
  FIRST(assignment)  = {IDENTIFIER}
  FIRST(expr/term)   = FIRST(factor) = NUMBER, STRING, true, false, IDENTIFIER, '('

How it fits into the pipeline:
  Source  →  scanner.scan()  →  ll1_parser.parse()  →  semantic_analyzer.analyze()
  Phase 1              Phase 2a              Phase 2b              Phase 3
"""

from token_types import DATA_TYPES, KEYWORDS


# ──────────────────────────────────────────────────────────────────────────────
#  Parse-error class
# ──────────────────────────────────────────────────────────────────────────────

class ParseError:
    def __init__(self, message: str, line: int = None):
        self.message = message
        self.line = line

    def __str__(self):
        prefix = f"[Line {self.line}] " if self.line else ""
        return f"{prefix}Syntax Error: {self.message}"


# ──────────────────────────────────────────────────────────────────────────────
#  Line-number helper  (same approach as semantic_analyzer)
# ──────────────────────────────────────────────────────────────────────────────

def _attach_lines(tokens):
    """Attach an approximate line number (based on ';' positions) to every token."""
    result = []
    line = 1
    for val, ttype in tokens:
        result.append((val, ttype, line))
        if val == ";":
            line += 1
    return result


# ──────────────────────────────────────────────────────────────────────────────
#  LL(1) Parser
# ──────────────────────────────────────────────────────────────────────────────

class LL1Parser:
    """
    Recursive-descent LL(1) parser.
    Each grammar rule is one method.  The methods return True on success.
    Errors are collected (no exception throwing) so all mistakes are reported.
    """

    # ── arithmetic / comparison operators ─────────────────────────────────────
    _ADDITIVE       = {"+", "-"}
    _MULTIPLICATIVE = {"*", "/", "%"}
    _COMPARISON     = {"==", "!=", "<", ">", "<=", ">="}
    _LOGICAL        = {"&&", "||"}

    def __init__(self, tokens):
        self._tokens = _attach_lines(tokens)
        self._pos    = 0
        self.errors: list[ParseError] = []

    # ── navigation helpers ─────────────────────────────────────────────────────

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

    def _match(self, value=None, ttype=None) -> bool:
        """Return True (and consume) if current token matches."""
        tok = self._current()
        if tok is None:
            return False
        val, tt, _ = tok
        if value is not None and val != value:
            return False
        if ttype is not None and tt != ttype:
            return False
        self._advance()
        return True

    def _expect(self, value=None, ttype=None) -> bool:
        """
        Like _match but records a ParseError on mismatch.
        Returns True on success, False on failure.
        """
        tok = self._current()
        line = tok[2] if tok else None

        if tok is None:
            desc = f"'{value}'" if value else ttype
            self.errors.append(ParseError(f"Expected {desc}, got end of input", line))
            return False

        val, tt, tok_line = tok
        if value is not None and val != value:
            self.errors.append(ParseError(
                f"Expected '{value}', got '{val}'", tok_line
            ))
            return False
        if ttype is not None and tt != ttype:
            self.errors.append(ParseError(
                f"Expected {ttype}, got {tt} ('{val}')", tok_line
            ))
            return False

        self._advance()
        return True

    def _skip_to_semicolon(self):
        """Error-recovery: discard tokens until ';' (inclusive)."""
        while self._current() and self._current()[0] != ";":
            self._advance()
        if self._current():
            self._advance()

    # ── grammar rules ──────────────────────────────────────────────────────────

    def _parse_program(self):
        """program → statement*"""
        while self._current() is not None:
            val, ttype, line = self._current()

            if ttype == "DATA_TYPE":
                self._parse_declaration()

            elif ttype == "IDENTIFIER":
                # FIRST(assignment) = IDENTIFIER followed by '='
                nxt = self._peek()
                if nxt and nxt[0] == "=":
                    self._parse_assignment()
                else:
                    self.errors.append(ParseError(
                        f"Unexpected identifier '{val}' — did you forget a type or '='?", line
                    ))
                    self._skip_to_semicolon()

            elif ttype == "KEYWORD":
                # keywords (if/while/for/return …) — not in scope of this grammar yet
                self._advance()

            elif val == ";":
                self._advance()   # empty statement

            else:
                self.errors.append(ParseError(
                    f"Unexpected token '{val}' ({ttype}) — statement must start with a type or identifier",
                    line
                ))
                self._skip_to_semicolon()

    def _parse_declaration(self):
        """
        declaration → DATA_TYPE IDENTIFIER [ '=' expr ] ( ',' IDENTIFIER [ '=' expr ] )* ';'
        Supports both:
            int x;
            int x = 5;
            int x, y, z;
            int x = 1, y = 2, z = 3;
        FIRST = DATA_TYPES
        """
        dtype_tok = self._current()
        line = dtype_tok[2]
        self._advance()                              # consume DATA_TYPE

        # Must be followed by IDENTIFIER
        tok = self._current()
        if tok is None or tok[1] != "IDENTIFIER":
            got = tok[0] if tok else "end of input"
            self.errors.append(ParseError(
                f"Expected variable name after '{dtype_tok[0]}', got '{got}'", line
            ))
            self._skip_to_semicolon()
            return

        # Parse first declarator
        self._advance()                              # consume IDENTIFIER
        if self._current() and self._current()[0] == "=":
            self._advance()                          # consume '='
            self._parse_expr(line)

        # Parse additional comma-separated declarators
        while self._current() and self._current()[0] == ",":
            self._advance()                          # consume ','

            tok = self._current()
            if tok is None or tok[1] != "IDENTIFIER":
                got = tok[0] if tok else "end of input"
                self.errors.append(ParseError(
                    f"Expected variable name after ',', got '{got}'", line
                ))
                self._skip_to_semicolon()
                return

            self._advance()                          # consume IDENTIFIER

            if self._current() and self._current()[0] == "=":
                self._advance()                      # consume '='
                self._parse_expr(line)

        self._expect(";")

    def _parse_assignment(self):
        """
        assignment → IDENTIFIER '=' expr ';'
        FIRST = IDENTIFIER (with lookahead '=')
        """
        id_tok  = self._current()
        line    = id_tok[2]
        self._advance()                              # consume IDENTIFIER
        self._advance()                              # consume '='  (already peeked)
        self._parse_expr(line)
        self._expect(";")

    def _parse_expr(self, line: int):
        """
        expr → term ( ('+' | '-' | comparison | logical) term )*
        Handles arithmetic, comparison (==, !=, <, >, <=, >=) and logical (&&, ||)
        """
        self._parse_term(line)

        while True:
            tok = self._current()
            if tok is None:
                break
            val, ttype, _ = tok
            if ttype == "OPERATOR" and val in (
                self._ADDITIVE | self._COMPARISON | self._LOGICAL
            ):
                self._advance()     # consume operator
                self._parse_term(line)
            else:
                break

    def _parse_term(self, line: int):
        """
        term → factor ( ('*' | '/' | '%') factor )*
        """
        self._parse_factor(line)

        while True:
            tok = self._current()
            if tok is None:
                break
            val, ttype, _ = tok
            if ttype == "OPERATOR" and val in self._MULTIPLICATIVE:
                self._advance()
                self._parse_factor(line)
            else:
                break

    def _parse_factor(self, line: int):
        """
        factor → NUMBER | STRING_LITERAL | 'true' | 'false' | IDENTIFIER | '(' expr ')'
        FIRST  = {NUMBER, STRING_LITERAL, true, false, IDENTIFIER, '('}
        """
        tok = self._current()

        if tok is None:
            self.errors.append(ParseError("Expected a value or expression, got end of input", line))
            return

        val, ttype, tok_line = tok

        if ttype == "NUMBER":
            self._advance()
            return

        if ttype == "STRING_LITERAL":
            self._advance()
            return

        if ttype == "CHAR_LITERAL":
            self._advance()
            return

        if val in ("true", "false"):
            self._advance()
            return

        if ttype == "IDENTIFIER":
            self._advance()
            return

        if val == "(":
            self._advance()                          # consume '('
            self._parse_expr(tok_line)
            self._expect(")")
            return

        # Unary minus: -NUMBER
        if val == "-" and ttype == "OPERATOR":
            self._advance()
            self._parse_factor(tok_line)
            return

        # Nothing matched — unexpected token in expression position
        self.errors.append(ParseError(
            f"Unexpected token '{val}' in expression", tok_line
        ))
        # Don't consume it — let the caller recover

    # ── public entry point ─────────────────────────────────────────────────────

    def parse(self) -> list[str]:
        """
        Run the LL(1) parse.
        Returns a list of syntax-error strings (empty = no errors).
        """
        self._parse_program()
        return [str(e) for e in self.errors]


# ──────────────────────────────────────────────────────────────────────────────
#  Convenience function  (called from app.py / GUI)
# ──────────────────────────────────────────────────────────────────────────────

def parse(tokens) -> list[str]:
    """
    tokens : list of (value, type) from scanner.scan()
    Returns a list of syntax-error strings.
    """
    return LL1Parser(tokens).parse()