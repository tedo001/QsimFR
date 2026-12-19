"""Tokenizer for the supported OpenQASM 3 subset."""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Token", "tokenize", "QASM3ParseError"]


class QASM3ParseError(ValueError):
    """Raised for malformed or unsupported OpenQASM 3 input."""


@dataclass(frozen=True)
class Token:
    kind: str  # ID, INT, FLOAT, DURATION, STRING, OP, HWQUBIT, ANNOTATION, PRAGMA, EOF
    value: str
    pos: int
    line: int

    def __repr__(self) -> str:
        return f"{self.kind}:{self.value!r}@{self.line}"


_OPS = sorted(
    ["**", "==", "!=", "<=", ">=", "&&", "||", "->", "<<", ">>", "+=", "-=", "*=", "/=", "++",
     "+", "-", "*", "/", "%", "<", ">", "=", "!", "~", "&", "|", "^", "@", "(", ")", "[", "]",
     "{", "}", ",", ";", ":", "."],
    key=len,
    reverse=True,
)

_NUM_RE = re.compile(r"(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_ID_RE = re.compile(r"[A-Za-z_\u0080-\uffff][A-Za-z0-9_\u0080-\uffff]*")
_UNITS = ("ns", "us", "µs", "ms", "dt", "s")


def tokenize(src: str) -> list[Token]:
    toks: list[Token] = []
    i, n, line = 0, len(src), 1
    stmt_start = True
    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            if j < 0:
                raise QASM3ParseError(f"unterminated comment at line {line}")
            line += src.count("\n", i, j)
            i = j + 2
            continue
        if ch == "@" and stmt_start and i + 1 < n and (src[i + 1].isalpha() or src[i + 1] == "_"):
            j = src.find("\n", i)
            j = n if j < 0 else j
            toks.append(Token("ANNOTATION", src[i + 1 : j].strip(), i, line))
            i = j
            continue
        if src.startswith("pragma", i) and stmt_start and (i + 6 >= n or not src[i + 6].isalnum()):
            j = src.find("\n", i)
            j = n if j < 0 else j
            toks.append(Token("PRAGMA", src[i + 6 : j].strip(), i, line))
            i = j
            continue
        if src.startswith("#pragma", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            toks.append(Token("PRAGMA", src[i + 7 : j].strip(), i, line))
            i = j
            continue
        if ch == '"':
            j = src.find('"', i + 1)
            if j < 0:
                raise QASM3ParseError(f"unterminated string at line {line}")
            toks.append(Token("STRING", src[i + 1 : j], i, line))
            i = j + 1
            stmt_start = False
            continue
        if ch == "$" and i + 1 < n and src[i + 1].isdigit():
            m = re.match(r"\d+", src[i + 1 :])
            toks.append(Token("HWQUBIT", m.group(0), i, line))
            i += 1 + len(m.group(0))
            stmt_start = False
            continue
        m = _NUM_RE.match(src, i)
        if m and (ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit())):
            text = m.group(0)
            j = m.end()
            unit = next((u for u in _UNITS if src.startswith(u, j) and not (
                j + len(u) < n and (src[j + len(u)].isalnum() or src[j + len(u)] == "_"))), None)
            if unit:
                toks.append(Token("DURATION", text + unit, i, line))
                j += len(unit)
            elif src.startswith("im", j) and not (j + 2 < n and src[j + 2].isalnum()):
                toks.append(Token("IMAG", text, i, line))
                j += 2
            else:
                kind = "INT" if re.fullmatch(r"\d+", text) else "FLOAT"
                toks.append(Token(kind, text, i, line))
            i = j
            stmt_start = False
            continue
        m = _ID_RE.match(src, i)
        if m:
            toks.append(Token("ID", m.group(0), i, line))
            i = m.end()
            stmt_start = False
            continue
        for op in _OPS:
            if src.startswith(op, i):
                toks.append(Token("OP", op, i, line))
                i += len(op)
                stmt_start = op in (";", "{", "}")
                break
        else:
            raise QASM3ParseError(f"unexpected character {ch!r} at line {line}")
    toks.append(Token("EOF", "", n, line))
    return toks
