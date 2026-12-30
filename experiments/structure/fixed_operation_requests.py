"""Hold Free's transferred references fixed through the S404 contour redraws."""

import argparse
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from score_stitch_vertex import compare, grade, parse_output, reference
from seam_fragments import signature

from experiments.structure import grade_operation_contours as prior
from sewable.gen.stitch_program import compact, expand

pred = prior.pred
store = prior.store
check = prior.check
STUDY = "fixed_operation_requests"
SPEC = Path("docs/fixed-operation-requests.md")
DRAW = "4cf5692fd8d49aa06daab353248a6d06c36dd559f6de3546143663d9daa22818"
PARTS = (
    "all",
    "seam_equal",
    "ease",
    "gather",
    "agree",
    "aligned_only",
    "mode_only",
    "neither",
)


def role(op):
    return op[0], None if op[0] == "seam_equal" else tuple(op[1])


def partition(ref, a, m):
    check(pair(*ref[1:3]) == pair(*a[1:3]) == pair(*m[1:3]))
    if role(a) == role(m):
        return "agree"
    if role(ref) == role(a):
        return "aligned_only"
    return "mode_only" if role(ref) == role(m) else "neither"


def evaluate(items, sig, ref):
    archive, raw, old = items
    check(
        old["input"][pred.STUDY] == sig[pred.STUDY]
        and old["input"][pred.original.STUDY]
        == archive["input"][pred.original.STUDY]
        == sig[pred.original.STUDY]
    )
    gt, truth = reference(ref)
    free = raw["drawing"]
    obj = free["geometry"]
    z, anchor, _ = grade(free, gt, truth, None)
    check(z["valid"] and all(z[m] == old["results"]["free"][m] for m in prior.FIELDS))
    ops = anchor["ops"]
    requested = [
        {pair(*op[1:3]): op for op in expand(obj, raw["rules"][k])}
        for k in ("aligned", "mode")
    ]
    check(all(len(r) == len(obj["stitches"]) for r in requested))
    keys = [pair(*op[1:3]) for op in ops]
    check(len(set(keys)) == len(ops) == z["matched"])
    labels = [
        partition(op, *(r[k] for r in requested))
        for k, op in zip(keys, ops, strict=True)
    ]
    bad = {"free": set(anchor["bad"])}
    for arm, out in archive["outputs"].items():
        check(out["geometry"]["stitches"] == obj["stitches"])
        valid = out["status"] == "ok"
        check(valid == old["results"][arm]["valid"])
        if valid:
            p = parse_output(compact(out["geometry"]), "geometry")[0]
            bad[arm] = compare(p, ops)
        else:
            bad[arm] = set(range(len(ops)))
    check(set(bad) == set(prior.ARMS) and len(bad["free"]) == z["over"])
    return {
        "complete": z["complete"],
        "target": len(gt.stitches),
        "issued": len(obj["stitches"]),
        "kinds": [op[0] for op in ops],
        "roles": labels,
        "bad": {k: sorted(v) for k, v in bad.items()},
    }


def tables(rows):
    total = []
    pairs = []
    for cohort in ("all", "complete"):
        sub = [r for r in rows if cohort == "all" or r["complete"]]
        n = len(sub)
        support = sum(len(r["roles"]) for r in sub)
        for arm in prior.ARMS:
            total.append(
                {
                    "cohort": cohort,
                    "arm": arm,
                    "n": n,
                    "reference": sum(r["target"] for r in sub),
                    "generated": sum(r["issued"] for r in sub),
                    "matched": support,
                    "passed": support - sum(len(r["bad"][arm]) for r in sub),
                    "whole": sum(int(r["complete"] and not r["bad"][arm]) for r in sub),
                }
            )
            if arm == "operation":
                continue
            for part in PARTS:
                size = gain = loss = plus = minus = active = base = 0
                for r in sub:
                    mask = {
                        i
                        for i, (k, u) in enumerate(
                            zip(r["kinds"], r["roles"], strict=True)
                        )
                        if part in ("all", k, u)
                    }
                    a = mask.intersection(r["bad"]["operation"])
                    b = mask.intersection(r["bad"][arm])
                    size += len(mask)
                    active += bool(mask)
                    base += len(mask) - len(b)
                    gain += len(b - a)
                    loss += len(a - b)
                    plus += len(a) < len(b)
                    minus += len(a) > len(b)
                pairs.append(
                    {
                        "cohort": cohort,
                        "control": arm,
                        "part": part,
                        "support": size,
                        "designs": active,
                        "baseline": base,
                        "operation": base + gain - loss,
                        "gain": gain,
                        "loss": loss,
                        "better": plus,
                        "worse": minus,
                        "tied": active - plus - minus,
                    }
                )
    index = {(v["cohort"], v["control"], v["part"]): v for v in pairs}

    def better(k, p):
        v = index["all", k, p]
        return int(v["gain"] > v["loss"])

    full = {v["arm"]: v["whole"] for v in total if v["cohort"] == "all"}
    flags = {
        "image": better("image", "all"),
        "mode": better("mode", "all"),
        "correct": better("mode", "aligned_only"),
        "retain": int(full["operation"] >= full["free"]),
    }
    return {
        "fixed_operation_requests.csv": total,
        "fixed_operation_pairs.csv": pairs,
        "fixed_operation_gate.csv": [{**flags, "mechanism": int(all(flags.values()))}],
    }


def run(root, paired, refs, archive, full, published):
    store.old.private(root)
    cfg = read(root / prior.STUDY / "protocol.json")
    check(
        cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and cfg["archives"][pred.STUDY] == DRAW
        and cfg["archives"][pred.original.STUDY] == pred.BASE
        and cfg["code"] == digest(Path(prior.__file__))
        and cfg["spec"] == digest(pred.SPEC)
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "base": digest(root / prior.STUDY / "protocol.json"),
        "archives": {
            pred.STUDY: DRAW,
            pred.original.STUDY: pred.BASE,
            prior.STUDY: archive,
        },
        "modules": [digest(Path(m.__file__)) for m in (store, pred, prior)],
        "syntax": digest(Path("sewable/gen/stitch_program.py")),
        "helpers": signature(
            (
                "score_stitch_vertex",
                "score_stitch_program",
                "predict_stitch_program",
                "score_coupled_images",
                "repair_rectangular_panels",
                "compare_visible_repairs",
                "solve_local_seam_graph",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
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
