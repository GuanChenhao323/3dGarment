"""Exchange predicted panel sets. Supply reference names only after both crosses are sealed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import grade_both as grade
from experiments.structure import predict_both as pred

dec = pred.dec
store = pred.store
SPEC = Path("docs/crossed-panel-sets.md")
CROSS = "crossed_sets"
NAMES = "supplied_sets"
ARMS = ("joint", "both")


class Reader:
    def __init__(self, m, scores):
        self.names = [k[0] for k in m["keys"] if len(k) == 1]
        self.bank = m["bank"]
        self.scores = scores
        keys = list(map(tuple, m["keys"]))
        vocab = [
            [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in vs]
            for k, vs in zip(keys, m["vocab"], strict=True)
        ]
        self.search = dec.Search(keys, vocab)
        self.solver = pred.both_cover.Conditional(self.search)

    def solve(self, i, arm, names, previous):
        if names is None:
            return {"failure": "missing_source"}
        if not set(names) <= set(self.names):
            return {"failure": "unavailable_panel"}
        if len(set(names)) != len(names):
            raise ValueError("Repeated slot")
        raw, merged = (a[i - 1] for a in self.scores[arm])
        reuse = next(
            (v for v in previous if "slots" in v and sorted(names) == v["slots"]), None
        )
        if reuse is None:
            flags = np.array([k in names for k in self.names])
            v = dec.attach(
                self.search, self.solver.solve(merged, flags), self.bank, raw
            )
        else:
            v = reuse
        dec.check(self.search, self.bank, v, raw, merged)
        if "actions" in v and v["slots"] != sorted(names):
            raise ValueError("Panel-set drift")
        return v

    def generate(self, i, items, sig, names=None):
        joint, both, *cross = items
        if both["input"][pred.original.STUDY] != sig[pred.original.STUDY]:
            raise ValueError("Unpaired source")
        diag = {"joint": joint["plans"]["joint"], "both": both["plans"]["both"]}
        if cross and (
            names is None
            or any(
                cross[0]["input"][k] != sig[k]
                for k in (pred.STUDY, pred.original.STUDY)
            )
        ):
            raise ValueError("Unexpected information")
        if bool(cross) != (names is not None):
            raise ValueError("Stage mismatch")
        plans = {}
        for a, b in (ARMS, ARMS[::-1]):
            prev = [diag[a]]
            if cross:
                prev.append(cross[0]["plans"][a])
            plans[a] = self.solve(i, a, names if cross else diag[b].get("slots"), prev)
        return {"plans": plans}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    tower,
    cells,
    trained,
    plans,
    full,
    published,
    supplied,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, paired = pred.load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    reader = Reader(m, scores)
    src = read(root / pred.STUDY / "protocol.json")
    if (
        src["fit"] != trained
        or src["paired"] != paired
        or src["code"] != digest(Path(pred.__file__))
        or src["spec"] != digest(pred.fit.SPEC)
        or src["archives"] != {pred.original.STUDY: pred.CONTROL}
    ):
        raise ValueError("Changed source model")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": paired,
        "fit": trained,
        "helpers": src["helpers"],
        "archives": {pred.original.STUDY: pred.CONTROL, pred.STUDY: plans},
        "modules": [
            digest(Path(k.__file__))
            for k in (pred, pred.both_cover, dec, store, pred.fit, pred.fit.loss)
        ],
    }
    if not supplied:
        store.stage(root, CROSS, tag, full, published, reader.generate)
        return
    pairs, refs, archive = supplied
    meta = read(root / grade.STUDY / "protocol.json")
    if (
        read(root / CROSS / "protocol.json") != tag
        or meta["refs"] != digest(Path(refs))
        or meta["archives"][pred.STUDY] != plans
        or meta["paired"] != paired
        or digest(Path(pairs) / "paired.json") != paired
    ):
        raise ValueError("Reference or crossed layout drift")
    tag["archives"][CROSS] = archive
    tag["refs"] = digest(Path(refs))
    pop = store.old.cohort(Path(pairs), Path(refs))

    def assisted(i, items, sig):
        panels = json.loads(pop[i - 1]["geometry_text"])["panels"]
        return reader.generate(i, items, sig, [p["name"] for p in panels])

    store.stage(root, NAMES, tag, full, published, assisted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    for k in ("trained", "plans"):
        p.add_argument(k)
    p.add_argument("--supplied", nargs=3, metavar=("PAIRED", "REFS", "CROSS_SHA"))
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
