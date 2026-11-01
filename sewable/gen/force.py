"""D-030 §3(a): forced completion of seam relations (decode only, graded as declared).

A free constrained prediction that leaves stitches without a seam relation (D-026 stitch_without_relation) is
completed after decoding. Every bare stitch gets one relation appended to the end of the `constraints` list. The
model still makes the declaration:
- it picks the type and, for ease / gather, the orientation (which edge is the long side `a`) by the log-probability
  of the relation head `"<type>",A,B` plus the delimiter that follows (`]` closes a seam_equal, `,` opens the factor);
- for ease / gather it then writes the factor itself (greedy, up to the closing `]`).
Nothing is read from the geometry, so iron rule 1 holds. A forced relation is graded like any other: a wrong type
is a false positive for the predicted type and a miss for the GT type.

Why not a grammar: the canonical target groups the seam relations by type (seam_equal, ease, gather, each sorted by
text), so "exactly one relation per stitch" is a partition of the stitch list into three sorted subsequences. An
EBNF needs a state per subset of stitches for that. The decoder accepts relations in any order, so appending after
the free decode reaches the same constraint without a per-record grammar or xgrammar.

`complete(text, geometry_text, lm)` returns the completed text and one provenance record per bare stitch. `lm` is
any object with `logprob_many(prefix, continuations) -> list of float` (log-probabilities scored from one shared
start, so the candidates are comparable) and `greedy(prefix, max_new_tokens) -> str`, both taking the assistant
text so far (the record's prompt is bound inside the object). `HFForcer` is the transformers
implementation used by `scripts/force_complete.py`.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .schema import text_to_pattern

SEAM_TYPES = ("seam_equal", "ease", "gather")
_BARE = re.compile(r"^stitch (\d+) .* has no seam relation")
_NUM = re.compile(r"\s*(-?\d+(?:\.\d+)?)\s*\]")


def _ref(x: Sequence[Any]) -> str:
    return json.dumps(list(x), separators=(",", ":"), ensure_ascii=False)


def bare_stitches(text: str, geometry_text: str) -> List[Tuple[int, list, list]]:
    """(stitch index, edge ref a, edge ref b) of every stitch the decoder reports without a seam relation."""
    _, _, problems = text_to_pattern(text, geometry_text=geometry_text)
    idx = sorted({int(m.group(1)) for p in problems for m in [_BARE.match(str(p))] if m})
    stitches = json.loads(geometry_text)["stitches"]
    return [(k, list(stitches[k][0]), list(stitches[k][1])) for k in idx]


def constraints_end(text: str) -> Optional[int]:
    """Index of the `]` closing the top-level `constraints` array, or None if the text is not complete JSON."""
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("constraints"), list):
        return None
    m = re.search(r'"constraints"\s*:\s*\[', text)
    if m is None:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(m.end() - 1, len(text)):
        ch = text[i]
        if in_str:
            esc = ch == "\\" and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
    return None


def _candidates(a: list, b: list) -> List[Tuple[str, list, list, str]]:
    """(type, long side, short side, head) for every admissible relation on the stitch."""
    out = [("seam_equal", a, b, f'seam_equal",{_ref(a)},{_ref(b)}]')]
    for t in ("ease", "gather"):
        for x, y in ((a, b), (b, a)):
            out.append((t, x, y, f'{t}",{_ref(x)},{_ref(y)},'))
    return out


def complete(text: str, geometry_text: str, lm: Any, max_factor_tokens: int = 8
             ) -> Tuple[str, List[Dict[str, Any]]]:
    """Append one model-declared seam relation per bare stitch. Returns (text, provenance records)."""
    bare = bare_stitches(text, geometry_text)
    if not bare:
        return text, []
    end = constraints_end(text)
    if end is None:
        return text, [{"stitch": k, "forced": False, "reason": "unparsable"} for k, _, _ in bare]
    head, tail = text[:end], text[end:]
    recs: List[Dict[str, Any]] = []
    for k, a, b in bare:
        pre = head + ("" if head.rstrip().endswith("[") else ",") + '["'
        cands = _candidates(a, b)
        scores = [float(v) for v in lm.logprob_many(pre, [c[3] for c in cands])]
        best = max(range(len(cands)), key=scores.__getitem__)
        t, x, y, h = cands[best]
        rec: Dict[str, Any] = {"stitch": k, "forced": True, "type": t, "a": x, "b": y,
                               "scores": {f"{c[0]}:{_ref(c[1])}": round(s, 4) for c, s in zip(cands, scores)}}
        rel = h
        if t != "seam_equal":
            gen = lm.greedy(pre + h, max_factor_tokens)
            m = _NUM.match(gen or "")
            if m is None:   # no factor: the relation is not written and the stitch stays bare (reported)
                rec.update(forced=False, reason="no_factor", generated=gen)
                recs.append(rec)
                continue
            rec["factor"] = float(m.group(1))
            rel = h + m.group(1) + "]"
        head = pre + rel
        recs.append(rec)
    return head + tail, recs


class HFForcer:
    """`lm` for `complete` on a transformers model: the record's prompt (chat template + image) is bound once."""

    def __init__(self, model: Any, processor: Any, prompt_text: str, image: Any = None):
        self.model, self.processor, self.prompt, self.image = model, processor, prompt_text, image
        self.tok = getattr(processor, "tokenizer", processor)

    def _ids(self, assistant_text: str):
        kw: Dict[str, Any] = {"text": [self.prompt + assistant_text], "return_tensors": "pt"}
        if self.image is not None:
            kw["images"] = [self.image]
        return self.processor(**kw).to(self.model.device)

    def logprob_many(self, prefix: str, continuations: Sequence[str]) -> List[float]:
        import torch
        seqs = [self._ids(prefix + c) for c in continuations]
        ids = [b["input_ids"][0] for b in seqs]
        pre = self._ids(prefix)["input_ids"][0]
        # the BPE boundary may merge the last prefix tokens into a candidate differently per candidate: score every
        # candidate from the longest token prefix they all share with the prefix text
        n0 = min([pre.shape[0]] + [x.shape[0] - 1 for x in ids])
        while n0 > 1 and not all(torch.equal(x[:n0], pre[:n0]) for x in ids):
            n0 -= 1
        out = []
        for b, x in zip(seqs, ids):
            with torch.no_grad():
                lp = torch.log_softmax(self.model(**b).logits[0, :-1].float(), -1)
            out.append(float(lp[n0 - 1:].gather(1, x[n0:, None]).sum()))
        return out

    def greedy(self, prefix: str, max_new_tokens: int) -> str:
        import torch
        batch = self._ids(prefix)
        with torch.no_grad():
            g = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        return self.tok.decode(g[0, batch["input_ids"].shape[1]:], skip_special_tokens=True)
