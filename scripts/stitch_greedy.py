"""One state per row of greedy HF generation. No beam search or reference fields."""

import math
from collections import Counter

from stitch_prefix import Prefix


class Greedy:
    """Use ASCII pieces from the Qwen vocabulary. Attribute each intervention to its field."""

    def __init__(self, tok, arm, batch):
        self.tok = tok
        self.states = [Prefix(arm) for _ in range(batch)]
        self.trace = [Counter() for _ in self.states]
        self.failed = [False] * batch
        self.pieces = [[] for _ in self.states]
        self.eos = tok.eos_token_id
        self.special = set(tok.all_special_ids)
        self.vocab = tok.get_vocab()
        self.by_first = None
        self.start = None
        self.cache = {}

    def piece(self, i):
        if i not in self.cache:
            self.cache[i] = self.decode(i)
        return self.cache[i]

    def decode(self, i):
        if i in self.special or i < 0 or i >= len(self.tok):
            return ""
        s = self.tok.decode(
            [i], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return s if s.isascii() and s.isprintable() and " " not in s else ""

    def fallback(self, node, logits):
        import torch

        if self.by_first is None:
            self.by_first = {}
            for s, i in self.vocab.items():
                if (
                    s
                    and s.isascii()
                    and s.isprintable()
                    and " " not in s
                    and i not in self.special
                ):
                    self.by_first.setdefault(s[0], []).append(i)
        pool = [
            i
            for c, ids in self.by_first.items()
            if node.trial(c)
            for i in ids
            if i < len(logits)
        ]
        if not pool:
            return
        pool.sort()
        scores = logits.index_select(0, torch.tensor(pool, device=logits.device))
        order = scores.argsort(descending=True, stable=True).tolist()
        for idx in order:
            i = pool[idx]
            cand = node.trial(self.piece(i))
            if cand is not None:
                if math.isfinite(float(logits[i])):
                    yield i, cand
                return

    def choose(self, j, best, logits):
        node = self.states[j]
        if self.failed[j] or node.done:
            return self.eos
        cand = node.trial(self.piece(best))
        if cand is None:
            self.trace[j][node.phase] += 1
            item = next(self.fallback(node, logits), None)
            if item is None:
                self.failed[j] = True
                return self.eos
            best, cand = item
        self.states[j] = cand
        self.pieces[j].append(self.piece(best))
        return best

    def __call__(self, input_ids, scores):
        import torch

        if self.start is None:
            self.start = input_ids.shape[1]
        if scores.shape[0] != len(self.states) or input_ids.shape[1] != self.start:
            raise ValueError("Expected one greedy step per call")
        self.start += 1
        top = scores.argmax(-1).tolist()
        picked = [self.choose(j, i, scores[j]) for j, i in enumerate(top)]
        ids = torch.tensor(picked, device=scores.device).unsqueeze(1)
        return scores.fill_(-float("inf")).scatter_(1, ids, 0.0)

    def diagnostics(self, texts):
        rows = []
        for j, (state, text) in enumerate(zip(self.states, texts, strict=True)):
            if "".join(self.pieces[j]) != text:
                raise ValueError("Actual decoding disagrees with token decisions")
            rows.append(
                {
                    "phase": state.phase,
                    "complete": state.done,
                    "dead_end": self.failed[j],
                    "tokens": len(self.pieces[j]),
                    "changes": dict(self.trace[j]),
                }
            )
        return rows
