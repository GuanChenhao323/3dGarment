"""Follow Tied Joint successes into a DXF readback and independent rest mesh."""

import argparse
from pathlib import Path

import paired8_transfer as transfer
from predict_stitch_program import digest, read

from experiments.structure import grade_gather_answer as parent
from experiments.structure.replay_gather_answer import DRAW
from sewable.gen.stitch_program import compact, expand

GRADE = "11f44024703d2bfaf716cda8fe8e7ffb2699a63bca03e828cd8c33bfad6e7577"
STUDY = "tied_answer_transfer"
ARMS = ("hh", "ha", "aa")
BASE = parent.draw.timing.draw.STUDY
audit = parent.old.audit


def reconstruct(draw, rec, policy, ref, trial):
    target = audit.reference(ref)
    base, record, p = audit.initial(draw, *target, None)
    trace = audit.as_trace(record)
    ctx = audit.mapping_of(p, ref, trace)
    z, q, _ = audit.geometry(
        p, ctx, trace, base, audit.failures(p), rec["solutions"][policy], trial["exact"]
    )
    obj = draw["geometry"]
    ops = expand(obj, rec["rules"][policy])
    chk = audit.program(
        q, z, ops, audit.expected(*target), obj["stitches"], trace, trial["exact"]
    )
    return chk, q, ops, trace["oracle"]


def evaluate(root, items, sig, ref):
    grade, answer, base = items
    if (
        grade["input"][parent.draw.STUDY] != sig[parent.draw.STUDY]
        or answer["input"][BASE] != sig[BASE]
        or grade["input"][BASE] != sig[BASE]
    ):
        raise ValueError("Disconnected parent")
    trial = grade["trials"]["tied"]
    row = answer["feedback"]["tied"]
    records = {}
    cache = {}
    for arm in ARMS:
        score = trial["scores"][arm]["final"]
        if not score["joint"]:
            records[arm] = None
            continue
        if arm == "aa" and not row["same"]:
            rec = row["a"]
            draw = rec["drawing"]
        else:
            rec = row["h"]
            draw = parent.draw.timing.entry(base, "coupled_image")["drawing"]
        key = compact([draw, rec["rules"][arm[1]], rec["solutions"][arm[1]]])
        # Same design, initial coordinates, instructions and solution imply the
        # same independent transfer. Check the complete parent score on reuse.
        if key not in cache:
            chk, q, ops, truth = reconstruct(draw, rec, arm[1], ref, trial)
            if not chk["joint"] or len(ops) != len(truth):
                raise ValueError("Invalid parent")
            cache[key] = (
                chk,
                {k: transfer.convert(root, q, ops, truth, k) for k in transfer.STAGES},
            )
        chk, r = cache[key]
        if any(score[k] != v for k, v in chk.items()):
            raise ValueError("S463 score drift")
        records[arm] = r
    h = trial["scores"]["hh"]["final"]
    preserved = {
        k: int(
            all(trial["scores"][k]["final"][m] >= h[m] for m in ("iou_ppm", "f1_ppm"))
        )
        for k in ARMS
    }
    return {
        "unseen": trial["unseen"],
        "novel": trial["novel"],
        "result": records,
        "preserved": preserved,
    }


def flags(row):
    if row is None:
        return {
            k: 0
            for k in (
                "joint",
                "dxf",
                "mesh",
                "retained",
                "warnings",
                "structural_fail",
                "reference_fail",
                "issued_fail",
            )
        }

    def ok(s):
        return int(bool(s["structural"]) and not s["bad"] and not s["own_bad"])

    d, m = [ok(row[k]) for k in transfer.STAGES]
    return {
        "joint": 1,
        "dxf": d,
        "mesh": m,
        "retained": d * m,
        "warnings": int(any(x.get("warnings", 0) for x in row.values())),
        "structural_fail": int(any(not x["structural"] for x in row.values())),
        "reference_fail": int(any(x.get("bad") for x in row.values())),
        "issued_fail": int(any(x.get("own_bad") for x in row.values())),
    }


def tables(rows):
    table = []
    for group in ("all", "unseen", "novel"):
        pop = [r for r in rows if group == "all" or r[group]]
        hh = [flags(r["result"]["hh"]) for r in pop]
        for arm in ARMS:
            obs = [flags(r["result"][arm]) for r in pop]
            pairs = list(zip(obs, hh, strict=True))
            table.append(
                {
                    "group": group,
                    "arm": arm,
                    "n": len(pop),
                    **{k: sum(r[k] for r in obs) for k in flags(None)},
                    "gain": sum(a["retained"] > b["retained"] for a, b in pairs),
                    "loss": sum(a["retained"] < b["retained"] for a, b in pairs),
                    "preserved_gain": sum(
                        a["retained"] > b["retained"] and r["preserved"][arm]
                        for (a, b), r in zip(pairs, pop, strict=True)
                    ),
                    "new_parents": sum(a["joint"] > b["joint"] for a, b in pairs),
                    "new_retained": sum(a["retained"] > b["joint"] for a, b in pairs),
                }
            )
    return {"tied_answer_transfer.csv": table}


def run(root, paired, refs, full, published):
    cfg = read(root / parent.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or cfg["archives"][parent.draw.STUDY] != DRAW
    ):
        raise ValueError("Changed inputs")
    pop = parent.store.old.cohort(paired, refs)
    tag = {
        "archives": {
            parent.STUDY: GRADE,
            parent.draw.STUDY: DRAW,
            BASE: parent.draw.ARCHIVES[BASE],
        },
        "code": digest(Path(__file__)),
        "spec": digest(Path("docs/answer-transfer.md")),
        "parent": digest(root / parent.STUDY / "protocol.json"),
        "transfer": digest(Path(transfer.__file__)),
        "resolution_mm": 25,
    }
    if full:
        parent.store.old.base.check(root / STUDY, "first")
    parent.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(root, items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
