import re
from token_types import KEYWORDS, DATA_TYPES, OPERATORS, SYMBOLS

# ── Token pattern ─────────────────────────────────────────────────────────────
# Order matters — longer / more-specific patterns must come FIRST:
#   1. String literals  (double or single quoted)
#   2. Two-char operators  (&&  ||  ==  !=  <=  >=)
#   3. Float literals   (must be before bare integers so 3.14 is one token)
#   4. Integer literals
#   5. Single-char operators / symbols
#   6. Identifiers / keywords  (word boundary \b … \b)

TOKEN_PATTERN = (
    r'(".*?"|\'.*?\''        # 1. string literals
    r'|&&|\|\|'              # 2a. logical operators
    r'|==|!=|<=|>='          # 2b. comparison operators
    r'|\d+\.\d+'             # 3. float  (MUST come before integer)
    r'|\d+'                  # 4. integer
    r'|[+\-*/%<>=!(){};,]'   # 5. single-char operators & symbols
    r'|\b[a-zA-Z_]\w*\b)'    # 6. identifiers / keywords
)


def classify(token: str) -> str:
    if token in KEYWORDS:
        return "KEYWORD"
    if token in DATA_TYPES:
        return "DATA_TYPE"
    if token in OPERATORS:
        return "OPERATOR"
    if token in SYMBOLS:
        return "SYMBOL"
    if re.match(r'^".*"$', token):          # double-quoted → STRING_LITERAL
        return "STRING_LITERAL"
    if re.match(r"^'.*'$", token):          # single-quoted → CHAR_LITERAL
        return "CHAR_LITERAL"
    if re.match(r'^\d+(\.\d+)?$', token):
        return "NUMBER"
    if re.match(r'^[a-zA-Z_]\w*$', token):
        return "IDENTIFIER"
    return "UNKNOWN"


def scan(code: str):
    """Return list of (token_value, token_type) pairs."""
    tokens = re.findall(TOKEN_PATTERN, code)
    return [(t, classify(t)) for t in tokens]