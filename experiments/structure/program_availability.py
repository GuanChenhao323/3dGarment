"""Measure training support without confusing the target with the generated topology."""

import argparse
import json
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import audit_fidelity_survival as hist
from experiments.structure import grade_program_vote as prev

pred = prev.pred
src = prev.src
store = prev.store
SPEC = Path("docs/program-availability.md")
STUDY = "program_availability"
ARCHIVES = {
    pred.STUDY: prev.ARCHIVES[pred.STUDY],
    prev.STUDY: "b480be85eea81454e54cd1e5357a233a239ee6feaa6e698072068823dae462a7",
    hist.ARCHIVE: hist.HISTORY,
}
SIZES = {"first": 1, "neighbors": 32, "all": None}
ARMS = ("geometry", "program")


def target(g, trace, truth):
    out = {}
    for (a, b, _), s in zip(g["stitches"], trace, strict=True):
        if s["source"] != "gt_match":
            raise ValueError("Incomplete")
        u, v = s["gt"]
        k, d, z, length = truth[pred.prior.pair(u, v)]
        edges = pred.prior.pair(a, b)
        if k == "seam_equal":
            out[edges] = (0, 0, 0)
        else:
            donor = tuple(a if tuple(u) == d else b)
            code = (1 if k == "ease" else 3) + int(edges[1] == donor)
            out[edges] = (code, z, length)
    if len(out) != len(truth):
        raise ValueError("Incomplete reference")
    return np.array([out[k] for k in sorted(out)], dtype=float)


def limits(ops, truth):
    role, z, length = truth.T
    t = ops[:, :, 0]
    kinds = np.ceil(t / 2) == np.ceil(role / 2)
    sides = t == role
    hit = sides & (
        np.abs(ops[:, :, 1] - z) * length / np.where(role >= 3, z, 1 + z) <= 3
    )
    return {
        "whole": int(hit.all(axis=1).any()),
        "combine": int(hit.any(axis=0).all()),
        "wrong_kind": int((~kinds.any(axis=0)).sum()),
        "wrong_side": int((kinds.any(axis=0) & ~sides.any(axis=0)).sum()),
        "wrong_amount": int((sides.any(axis=0) & ~hit.any(axis=0)).sum()),
        "closest": int((~hit).sum(axis=1).min()),
    }


def assess(arm, txt, bank, history, truth, proposal, grade):
    b = history["results"][
        "geometry_procedure" if arm == "geometry" else "program_emitted"
    ]
    r = {k: b[k] for k in ("complete", "t2", "verified", "joint", "full_rule")}
    if b["generation_rejected"]:
        return {"key": "rejected", **r}
    g = json.loads(txt)
    g.pop("relations", None)
    pool = bank.get(pred.key(g), [])
    r["key"] = "seen" if pool else "new"
    if not r["complete"]:
        return r
    gt = target(g, history["proof"][arm]["initial"], truth)
    r["requests"] = len(gt)
    if not pool:
        r["limits"] = {
            k: {
                "whole": 0,
                "combine": 0,
                "wrong_kind": len(gt),
                "wrong_side": 0,
                "wrong_amount": 0,
                "closest": len(gt),
            }
            for k in SIZES
        }
        return r
    x = np.asarray([a for _, a, _ in pool])
    e = np.log(np.maximum(1, x)) - np.log(np.maximum(1, pred.lengths(g)))
    order = np.argsort(np.mean(e**2, axis=(1, 2)), kind="stable")
    ops = np.asarray([pool[int(j)][2] for j in order])
    r["limits"] = {k: limits(ops[:n], gt) for k, n in SIZES.items()}
    if arm == "geometry":
        if proposal["info"]["selected"] != [pool[int(j)][0] for j in order[:32]]:
            raise ValueError("Different neighbor order")
        for m in pred.MODES:
            bound = r["limits"]["neighbors"]["combine" if m == "marginal" else "whole"]
            if grade[m]["full_rule"] > bound:
                raise ValueError("Invalid bound")
    return r


def tables(rows):
    if (len(rows), sum(r["novel"] for r in rows), sum(r["unseen"] for r in rows)) != (
        500,
        42,
        111,
    ):
        raise ValueError("Target support drift")
    cells = []
    caps = []
    for arm in ARMS:
        for field in ("key", "novel", "unseen"):
            for level in (0, 1):
                for seen in ("rejected", "new", "seen"):
                    sub = [
                        r[arm]
                        for r in rows
                        if r[field] == level and r[arm]["key"] == seen
                    ]
                    cells.append(
                        {
                            "arm": arm,
                            "target": field,
                            "absent": level,
                            "generated": seen,
                            "n": len(sub),
                            **{
                                k: sum(x[k] for x in sub)
                                for k in (
                                    "complete",
                                    "t2",
                                    "verified",
                                    "joint",
                                    "full_rule",
                                )
                            },
                        }
                    )
        complete = [r[arm] for r in rows if r[arm]["complete"]]
        for pool in SIZES:
            v = [r["limits"][pool] for r in complete]
            caps.append(
                {
                    "arm": arm,
                    "pool": pool,
                    "n": len(rows),
                    "complete": len(v),
                    "requests": sum(r["requests"] for r in complete),
                    **{k: sum(t[k] for t in v) for k in v[0]},
                }
            )
    return {"program_key_transfer.csv": cells, "program_availability.csv": caps}


def run(root, val, adr, refs, full, published):
    data = val.parent / "paired"
    bank, h = pred.load_bank(root, data)
    hashes, get, _, cases, texts, truth = src.load_sources(val, adr, refs)
    labels = data / "geometry.val.jsonl"
    if (
        digest(labels) != read(data / "paired.json")["val"]["geometry"]["sha256"]
        or read(root / pred.STUDY / "protocol.json")["bank"] != h
    ):
        raise ValueError("Bank or labels")
    valrows = list(pred.records(labels))
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "draw": hashes,
        "refs": digest(refs),
        "val": digest(labels),
        "bank": h,
        "modules": [digest(Path(m.__file__)) for m in (pred, prev, hist, store)],
        "helpers": signature(
            (
                "paired8_transfer",
                "score_rule_recovery",
                "paired_program_peers",
                "probe_mate_length",
            )
        ),
    }

    def process(i, items, sig):
        p, b, t = items
        _, history, dep = get(i)
        ref = truth[i - 1]
        x = valrows[i - 1]
        if not (
            t["group"] == b["group"]
            and b["input"][pred.STUDY] == sig[pred.STUDY]
            and p["draw"] == dep["draw8"]
            and all(
                x[k] == ref[k] == cases[i - 1][k]
                for k in ("design_id", "garment_id", "images")
            )
        ):
            raise ValueError("Bad join")
        obj = json.loads(pred.target_of(x))
        y = prev.grader.expected(*src.reference(ref))
        return {
            "grade": dep["grade8"],
            "key": int(pred.key(obj) not in bank),
            "novel": t["novel"],
            "unseen": t["unseen"],
            **{
                a: assess(
                    a, texts[a][i - 1], bank, history, y, p["result"], b["scores"]
                )
                for a in ARMS
            },
        }

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
