"""Attribute changes to one consistent cyclic correspondence per garment."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_boundary_energy as a
from experiments.structure import grade_ordinal_cover as b

old = a.old
store = a.pred.store
STUDY = "boundary_program_order"
FIRST = "7168ea81ebfc64518c4fbe9363a3967f46901ada5c316dfb5585a297066cd55c"
ARMS = (*a.ARMS, *b.pred.ARMS)
MODES = ("exact", "sewn")
READERS = ("operations", "mode")


def evaluate(items, sig, ref):
    g, h, height, slot, energy, ordinal = items
    keys = (a.pred.prior.STUDY, a.control.pred.STUDY)
    if (
        any(g["input"][k] != sig[k] or h["input"][k] != sig[k] for k in keys)
        or g["input"][a.pred.STUDY] != sig[a.pred.STUDY]
        or h["input"][b.pred.STUDY] != sig[b.pred.STUDY]
        or any(g[k] != h[k] for k in ("group", "unseen", "novel", "miss", "blocked"))
        or g["outputs"]["height"] != h["outputs"]["height"]
    ):
        raise ValueError("Cross-study mismatch")
    plans = {
        "height": height["plans"]["height"],
        "slot": slot["plans"]["slot"],
        **energy["plans"],
        **ordinal["plans"],
    }
    gt = old.old.structure(json.loads(ref["geometry_text"]))
    truth = annotated(gt, truth=old.expected(*old.reference(ref)))
    targets = {m: rings(truth, m == "sewn") for m in MODES}
    scores = {**g["outputs"], **h["outputs"]}
    out = {}
    for k in ARMS:
        p = plans[k]
        if bool(p.get("actions")) == bool(scores[k]["failed"]):
            raise ValueError("Failure drift")
        out[k] = {}
        for reader in READERS:
            data = annotated(named(p), ops=p[reader]) if "actions" in p else None
            result = {
                m: match(rings(data, m == "sewn"), targets[m]) if data else 0
                for m in MODES
            }
            if result["exact"] > result["sewn"] or any(
                bool(result[m]) != bool(scores[k][metric])
                for m, metric in (("exact", "exact"), ("sewn", "oriented"))
            ):
                raise ValueError("Order drift")
            out[k][reader] = result
    return {"outputs": out, "novel": g["novel"], "unseen": g["unseen"]}


def transitions(pairs):
    # Ranks 1 through 3 identify the first unsatisfied requirement.
    change = {}
    for name, reverse in (("gain", False), ("loss", True)):
        counts = Counter(
            (x if reverse else y)
            for x, y in pairs
            if (x > 0 and not y if reverse else y > 0 and not x)
        )
        for j, k in enumerate(("kind", "side", "value", "full"), 1):
            change[name + "_" + k] = counts[j]
    keep = [(x, y) for x, y in pairs if x and y]
    change.update(
        kept=len(keep),
        kept_gain=sum(x < 4 and y == 4 for x, y in keep),
        kept_loss=sum(x == 4 and y < 4 for x, y in keep),
        neither=sum(not x and not y for x, y in pairs),
    )
    return change


def tables(rows):
    totals = []
    flow = []
    for group, n in old.SUPPORT.items():
        seq = [z["outputs"] for z in rows if group == "all" or z[group]]
        if len(seq) != n:
            raise ValueError("Cohort drift")
        for arm in ARMS:
            for m in MODES:
                pred = [r[arm]["operations"][m] for r in seq]
                mode = [r[arm]["mode"][m] for r in seq]
                base = [r["height"]["operations"][m] for r in seq]
                info = {"group": group, "arm": arm, "ring": m, "n": n}
                totals.append(
                    {
                        **info,
                        **{
                            prefix + k: sum(t >= i for t in results)
                            for prefix, results in (("", pred), ("mode_", mode))
                            for i, k in enumerate(
                                ("structure", "type_ok", "side_ok", "full"), 1
                            )
                        },
                        "pred_only": sum(
                            x == 4 and y < 4 for x, y in zip(pred, mode, strict=True)
                        ),
                        "mode_only": sum(
                            x < 4 and y == 4 for x, y in zip(pred, mode, strict=True)
                        ),
                    }
                )
                if arm != "height":
                    flow.append(
                        {**info, **transitions(list(zip(base, pred, strict=True)))}
                    )
    return {"boundary_order.csv": totals, "boundary_transitions.csv": flow}


def run(root, paired, refs, archive, full, published):
    config = {}
    for module, seal in ((a, FIRST), (b, archive)):
        src = root / module.STUDY
        cfg = read(src / "protocol.json")
        if (
            digest(src / "all/done.json") != seal
            or cfg["code"] != digest(Path(module.__file__))
            or cfg["paired"] != digest(paired / "paired.json")
            or cfg["refs"] != digest(refs)
        ):
            raise ValueError("Unsealed inputs")
        config[module.STUDY] = cfg["archives"]
    paths = {k: config[a.STUDY][k] for k in (a.pred.prior.STUDY, a.control.pred.STUDY)}
    if any(config[b.STUDY][k] != v for k, v in paths.items()):
        raise ValueError("Different controls")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(Path("docs/boundary-program-order.md")),
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "archives": {
            a.STUDY: FIRST,
            b.STUDY: archive,
            **paths,
            a.pred.STUDY: config[a.STUDY][a.pred.STUDY],
            b.pred.STUDY: config[b.STUDY][b.pred.STUDY],
        },
        "modules": [digest(Path(x.__file__)) for x in (old, store, a, b)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_stitch_program",
                "score_rule_recovery",
                "stitch_topology",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = old.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
