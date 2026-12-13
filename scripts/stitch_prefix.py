"""Prefix recognizer for the paired image targets, including live stitch addresses."""

import copy
import json
import math

import regex

from sewable.core.constraints import GATHER_MIN
from sewable.gen.stitch_program import ARMS, compact

U = r"(?:0|[1-9][0-9]*)"
INT = "-?" + U
NUM = INT + r"(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
PT = rf"\[{INT},{INT}\]"
EDGE = rf'\["(?:line"|quad",{PT}|cubic",{PT},{PT}|arc",{NUM})\]'
HEAD = r'\{"meta":\{"units":"mm","n_panels":([1-9][0-9]*),"n_stitches":([1-9][0-9]*),"compact_mirror":0\},"panels":\['
NAME = r'\{"name":"([A-Za-z0-9_.\-]+)"'
PLACE = r',"place":\[' + ",".join([INT] * 6) + r"\]\}"
RULE = rf'(?:0|\["(?:gather|ease)",[01],{NUM}\])'
PATTERNS = {
    "head": HEAD,
    "name": NAME,
    "verts": r',"verts":\[',
    "point": PT + r"(,|\])",
    "edges": r',"edges":\[',
    "more_edge": EDGE + ",",
    "last_edge": EDGE + r"\]",
    "place": PLACE,
    "next": ",",
    "stitches": r'\],"stitches":\[',
    "join": r"\[",
    "flip": r"[01]\]",
    "another": ",",
    "relations": r'\],"relations":\[',
    "more_rule": RULE + ",",
    "last_rule": RULE + r"\]",
    "end": r"\}",
    "close": r"\]\}",
}
MATCH = {k: regex.compile(v) for k, v in PATTERNS.items()}


class Prefix:
    """A greedy decoder may branch at a BPE boundary, including inside a number."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("Unknown target")
        self.arm = arm
        self.phase = "head"
        self.buffer = ""
        self.names = frozenset()
        self.live = frozenset()
        self.joins = 0
        self.rules = 0

    @property
    def done(self):
        return self.phase == "done"

    def trial(self, piece):
        node = copy.copy(self)
        return node if piece and node.feed(piece) else None

    def feed(self, piece):
        """Consume in place. Discard this state if a transition fails."""
        text = self.buffer + piece
        self.buffer = ""
        while text:
            t = self.phase
            if self.done:
                return False
            if t in ("a", "b"):
                stop = text.find("],")
                if stop < 0:
                    if not any(v.startswith(text) for v in self.live):
                        return False
                    self.buffer = text
                    return True
                key, text = text[: stop + 2], text[stop + 2 :]
                if key not in self.live:
                    return False
                self.live = self.live - {key}
                self.phase = "b" if t == "a" else "flip"
                continue
            match = MATCH[t].match(text, partial=True)
            if not match:
                return False
            if match.partial:
                self.buffer = text
                return True
            if not self.advance(t, match):
                return False
            text = text[match.end() :]
        return True

    def advance(self, t, m):
        if t == "head":
            if max(map(len, m.groups())) > 8:
                return False
            self.panels, self.stitches = map(int, m.groups())
            self.phase = "name"
        elif t == "name":
            name = m[1]
            if name in self.names:
                return False
            self.names = self.names | {name}
            self.name = name
            self.vertices = 0
            self.phase = "verts"
        elif t == "verts":
            self.phase = "point"
        elif t == "point":
            self.vertices += 1
            if m[1] == "]":
                if self.vertices < 2:
                    return False
                self.phase = "edges"
        elif t == "edges":
            self.remaining = self.vertices
            self.phase = "more_edge"
        elif t in ("more_edge", "last_edge"):
            self.remaining -= 1
            self.phase = (
                "place"
                if not self.remaining
                else ("last_edge" if self.remaining == 1 else "more_edge")
            )
        elif t == "place":
            self.live = self.live | {
                compact([self.name, j]) + "," for j in range(self.vertices)
            }
            self.phase = "next" if len(self.names) < self.panels else "stitches"
        elif t == "next":
            self.phase = "name"
        elif t in ("stitches", "another"):
            self.phase = "join"
        elif t == "join":
            if len(self.live) < 2:
                return False
            self.phase = "a"
        elif t == "flip":
            self.joins += 1
            self.phase = (
                "another"
                if self.joins < self.stitches
                else ("relations" if self.arm == "program" else "close")
            )
        elif t == "relations":
            self.phase = "more_rule" if self.stitches > 1 else "last_rule"
        elif t in ("more_rule", "last_rule"):
            try:
                rule = json.loads(m[0][:-1])
                if rule:
                    kind, _, value = rule
                    if (
                        not math.isfinite(value)
                        or (kind == "ease" and not 0 <= value <= 0.5)
                        or (kind == "gather" and value < 1 + GATHER_MIN)
                    ):
                        return False
            except (ValueError, OverflowError):
                return False
            self.rules += 1
            self.phase = (
                "end"
                if self.rules == self.stitches
                else ("last_rule" if self.rules + 1 == self.stitches else "more_rule")
            )
        elif t in ("end", "close"):
            self.phase = "done"
        else:
            raise ValueError("Unknown transition")
        return True
