"""Check the best attainable instruction levels on the exact S314 plans."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_bundles import levels, options_for
from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from seam_fragments import signature
from typed_capacity import catalog

from experiments.structure import boundary_program_order as prior

STUDY = "boundary_command_support"
SPEC = Path("docs/boundary-command-support.md")
store = prior.store
old = prior.old
pred = prior.a.pred
FIT = "e2621e6ccc68e22dc64a17e68f34da304a39ab06a383b5683c6199cc2af4ebf2"
PLANS = "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776"
ORDER = "1a348590fb86f0d3e191f7cc84ea9c7117eceac9b101b52fba10f832d4e7c111"
GROUPS = {**old.SUPPORT, "new": 27, "common": 309}
MENUS = ("emitted", "bundle", "independent")


def errors(z, emitted, target):
    if len(emitted) != len(target) or not 1 <= z[0] <= z[1] <= z[2] <= 4:
        raise ValueError("Inconsistent signed orders")
    x = Counter(emitted)
    y = Counter(target)
    g = x["gather"] - y["gather"]
    e = x["ease"] - y["ease"]
    if z[0] > 1 and x != y:
        raise ValueError("Incompatible command counts")
    if z[0] > 1:
        return {}
    menu = "choice" if z[1] >= 2 else "recombine" if z[2] >= 2 else "unsupported"
    count = "both" if g and e else "gather" if g else "ease" if e else "assignment"
    return {"menu": menu, "count": count, "dg": g, "de": e}


def evaluate(items, sig, ref, bank):
    generated, record = items
    if record["input"][pred.STUDY] != sig[pred.STUDY]:
        raise ValueError("Wrong proposal")
    p = generated["plans"]["joint"]
    base = record["outputs"]["height"]["operations"]["sewn"]
    score = record["outputs"]["joint"]["operations"]["sewn"]
    gt = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    target = rings(annotated(gt, truth=truth), True)
    src = rings(annotated(shape(p["actions"]), ops=p["operations"]), True)
    z = levels(src, target, options_for(p, bank))
    if z[0] != score or (not score and any(z)):
        raise ValueError("Signed replay mismatch")
    fail = (
        errors(
            z,
            [op[0] if op else "seam_equal" for op in p["operations"]],
            [op[0] for op in truth.values()],
        )
        if score
        else {}
    )
    return {
        "novel": record["novel"],
        "unseen": record["unseen"],
        "new": bool(score and not base),
        "common": bool(score and base),
        "levels": list(z),
        "error": fail,
    }


def tables(rows):
    counts = []
    cause = []
    for g, n in GROUPS.items():
        seq = [z for z in rows if g == "all" or z[g]]
        if len(seq) != n:
            raise ValueError("Different cohort")
        for i, k in enumerate(MENUS):
            counts.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{
                        key: sum(r["levels"][i] >= j for r in seq)
                        for j, key in enumerate(("signed", "kind", "donor", "full"), 1)
                    },
                }
            )
        fail = [z["error"] for z in seq if z["error"]]
        for subset in ("all", "choice", "recombine", "unsupported"):
            f = [r for r in fail if subset == "all" or r["menu"] == subset]
            cause.append(
                {
                    "group": g,
                    "subset": subset,
                    "n": len(f),
                    **{
                        v: sum(r["count"] == v for r in f)
                        for v in ("assignment", "gather", "ease", "both")
                    },
                    "fewer_gathers": sum(r["dg"] < 0 for r in f),
                    "more_gathers": sum(r["dg"] > 0 for r in f),
                    "fewer_ease": sum(r["de"] < 0 for r in f),
                    "more_ease": sum(r["de"] > 0 for r in f),
                }
            )
    return {"boundary_menu.csv": counts, "boundary_kind.csv": cause}


def check(root, paired, refs):
    cfg = read(root / prior.STUDY / "protocol.json")
    info = read(root / pred.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if (
        digest(path) != pred.dec.FIT
        or info["fit"] != FIT
        or digest(root / pred.fit.STUDY / "all/done.json") != FIT
        or cfg["archives"][pred.STUDY] != PLANS
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or info["paired"] != cfg["paired"]
    ):
        raise ValueError("Training or manifest drift")
    return cfg, read(path)


def run(root, paired, refs, full, published):
    cfg, model = check(root, paired, refs)
    bank = catalog(model)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": FIT,
        "bank": pred.dec.FIT,
        "archives": {pred.STUDY: PLANS, prior.STUDY: ORDER},
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(v.__file__)) for v in (prior, old, store, pred)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "typed_capacity",
                "score_anonymous_beam",
                "score_stitch_program",
                "score_rule_recovery",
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
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], bank),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
