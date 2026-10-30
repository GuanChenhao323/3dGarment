"""Pure-python validator for the SGSL grammar (stand-in for XGrammar in tests and offline evaluation).

It interprets the EBNF text returned by `sewable.gen.schema.grammar_ebnf()` directly, so the grammar that
constrains decoding on the server and the grammar checked here cannot drift apart. Supported EBNF subset
(XGrammar / GBNF dialect): `name ::= expr`, sequences, `|`, `( )`, postfix `? * +`, string literals with
escapes (\\" \\\\ \\n \\t \\xHH \\uHHHH) and character classes `[...]` / `[^...]` with ranges and escapes.
Matching is PEG-style (ordered choice, greedy repetition); the SGSL grammar is deterministic (every
alternative starts with a distinct literal), so PEG acceptance equals CFG acceptance for it.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

Node = tuple


class GrammarError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# EBNF parsing
# ---------------------------------------------------------------------------------------------
_ESC = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "]": "]", "[": "[", "-": "-", "/": "/",
        "^": "^", "'": "'", "b": "\b", "f": "\f"}


def _read_escape(src: str, i: int) -> Tuple[str, int]:
    """src[i] == '\\'. Returns (char, next index)."""
    c = src[i + 1]
    if c == "x":
        return chr(int(src[i + 2:i + 4], 16)), i + 4
    if c == "u":
        return chr(int(src[i + 2:i + 6], 16)), i + 6
    if c in _ESC:
        return _ESC[c], i + 2
    return c, i + 2


def _tokenize(src: str) -> List[Tuple[str, object]]:
    toks: List[Tuple[str, object]] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
        elif c == "#":
            while i < n and src[i] != "\n":
                i += 1
        elif src.startswith("::=", i):
            toks.append(("def", None))
            i += 3
        elif c == '"':
            i += 1
            buf = []
            while i < n and src[i] != '"':
                if src[i] == "\\":
                    ch, i = _read_escape(src, i)
                    buf.append(ch)
                else:
                    buf.append(src[i])
                    i += 1
            if i >= n:
                raise GrammarError("unterminated string literal")
            toks.append(("lit", "".join(buf)))
            i += 1
        elif c == "[":
            i += 1
            neg = False
            if i < n and src[i] == "^":
                neg = True
                i += 1
            items: List[str] = []
            while i < n and src[i] != "]":
                if src[i] == "\\":
                    ch, i = _read_escape(src, i)
                else:
                    ch, i = src[i], i + 1
                items.append(ch)
                # a raw '-' between two items forms a range (escaped '-' was consumed above as a char)
                if i < n - 1 and src[i] == "-" and src[i + 1] != "]":
                    i += 1
                    if src[i] == "\\":
                        hi, i = _read_escape(src, i)
                    else:
                        hi, i = src[i], i + 1
                    items[-1] = (items[-1], hi)  # type: ignore[assignment]
            if i >= n:
                raise GrammarError("unterminated character class")
            i += 1
            ranges = tuple(x if isinstance(x, tuple) else (x, x) for x in items)
            toks.append(("cls", (neg, ranges)))
        elif c in "|()?*+":
            toks.append((c, None))
            i += 1
        else:
            m = re.match(r"[A-Za-z_][A-Za-z0-9_\-]*", src[i:])
            if not m:
                raise GrammarError(f"unexpected character {c!r} in grammar at {i}")
            toks.append(("id", m.group(0)))
            i += len(m.group(0))
    return toks


class _P:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else ("eof", None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def rules(self) -> Dict[str, Node]:
        out: Dict[str, Node] = {}
        while self.peek()[0] != "eof":
            kind, name = self.take()
            if kind != "id" or self.take()[0] != "def":
                raise GrammarError(f"expected 'name ::=' near token {self.i}")
            out[str(name)] = self.alt()
        return out

    def at_rule_start(self) -> bool:
        return self.peek()[0] == "id" and self.peek(1)[0] == "def"

    def alt(self) -> Node:
        opts = [self.seq()]
        while self.peek()[0] == "|":
            self.take()
            opts.append(self.seq())
        return opts[0] if len(opts) == 1 else ("alt", tuple(opts))

    def seq(self) -> Node:
        items = []
        while True:
            k = self.peek()[0]
            if k in ("eof", "|", ")") or self.at_rule_start():
                break
            items.append(self.postfix())
        if not items:
            return ("seq", ())
        return items[0] if len(items) == 1 else ("seq", tuple(items))

    def postfix(self) -> Node:
        node = self.atom()
        while self.peek()[0] in ("?", "*", "+"):
            op = self.take()[0]
            lo, hi = {"?": (0, 1), "*": (0, None), "+": (1, None)}[op]
            node = ("rep", node, lo, hi)
        return node

    def atom(self) -> Node:
        kind, val = self.take()
        if kind == "lit":
            return ("lit", val)
        if kind == "cls":
            return ("cls", val[0], val[1])  # type: ignore[index]
        if kind == "id":
            return ("ref", val)
        if kind == "(":
            node = self.alt()
            if self.take()[0] != ")":
                raise GrammarError("missing ')'")
            return node
        raise GrammarError(f"unexpected token {kind}")


def parse_ebnf(src: str) -> Dict[str, Node]:
    rules = _P(_tokenize(src)).rules()
    for name, node in rules.items():
        for ref in _refs(node):
            if ref not in rules:
                raise GrammarError(f"rule {name} references undefined rule {ref}")
    if "root" not in rules:
        raise GrammarError("grammar has no root rule")
    return rules


def _refs(node: Node):
    k = node[0]
    if k == "ref":
        yield node[1]
    elif k in ("seq", "alt"):
        for x in node[1]:
            yield from _refs(x)
    elif k == "rep":
        yield from _refs(node[1])


# ---------------------------------------------------------------------------------------------
# matching
# ---------------------------------------------------------------------------------------------
class _Matcher:
    def __init__(self, rules: Dict[str, Node], text: str):
        self.r = rules
        self.s = text
        self.far = 0
        self.far_expect: Optional[str] = None

    def fail(self, pos: int, what: str) -> int:
        if pos >= self.far:
            self.far, self.far_expect = pos, what
        return -1

    def m(self, node: Node, pos: int) -> int:
        k = node[0]
        s = self.s
        if k == "lit":
            lit = node[1]
            return pos + len(lit) if s.startswith(lit, pos) else self.fail(pos, repr(lit))
        if k == "cls":
            if pos >= len(s):
                return self.fail(pos, "character")
            ch = s[pos]
            hit = any(lo <= ch <= hi for lo, hi in node[2])
            return pos + 1 if hit != node[1] else self.fail(pos, "character class")
        if k == "ref":
            return self.m(self.r[node[1]], pos)
        if k == "seq":
            for x in node[1]:
                pos = self.m(x, pos)
                if pos < 0:
                    return -1
            return pos
        if k == "alt":
            for x in node[1]:
                q = self.m(x, pos)
                if q >= 0:
                    return q
            return -1
        if k == "rep":
            _, sub, lo, hi = node
            cnt = 0
            while hi is None or cnt < hi:
                q = self.m(sub, pos)
                if q < 0 or q == pos:
                    break
                pos, cnt = q, cnt + 1
            return pos if cnt >= lo else -1
        raise GrammarError(f"bad node {k}")


@lru_cache(maxsize=8)
def _compiled(src: str) -> Dict[str, Node]:
    return parse_ebnf(src)


def check(text: str, grammar: Optional[str] = None, target: str = "full") -> Tuple[bool, str]:
    """(ok, message). `grammar` defaults to `schema.grammar_ebnf(target)`."""
    if grammar is None:
        from .schema import grammar_ebnf
        grammar = grammar_ebnf(target)
    rules = _compiled(grammar)
    if not isinstance(text, str):
        return False, "not a string"
    m = _Matcher(rules, text)
    end = m.m(rules["root"], 0)
    if end == len(text):
        return True, "ok"
    pos = m.far if end < 0 else max(end, m.far)
    ctx = text[max(0, pos - 30):pos] + "‸" + text[pos:pos + 30]
    return False, f"grammar violation at char {pos} (expected {m.far_expect}): ...{ctx}..."


def conforms(text: str, target: str = "full") -> bool:
    return check(text, target=target)[0]
