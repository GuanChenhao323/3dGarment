"""Privileged amount substitution on the 54 preselected numerical misses only."""

import argparse
from pathlib import Path

import torch
from compare_visible_repairs import pair
from predict_stitch_program import digest, read
from score_rule_recovery import agreement
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import early_program_errors as parent
from sewable.gen.stitch_program import compact, expand

old = parent.old
draw = old.draw
store = old.store
audit = old.audit
STUDY = "amount_timing_oracle"
SPEC = Path("docs/amount-timing-oracle.md")
ARCHIVES = {
    parent.STUDY: "efa398d65a74511aced697ada2fd879123e3881198322ea9ebd46eff6b56ee07",
    **parent.ARCHIVES,
}


def repair(codes, trace, truth):
    result = []
    kinds = set()
    for code, t in zip(codes, trace, strict=True):
        if t["source"] != "gt_match":
            raise ValueError("Incomplete transfer")
        x, y = t["gt"]
        kind, donor, value, length = truth[pair(x, y)]
        if kind == "seam_equal":
            if code != 0:
                raise ValueError("Wrong type")
        else:
            if code[:2] != [kind, int(tuple(y) == donor)]:
                raise ValueError("Wrong type or donor")
            op = [kind, donor, None, code[2]]
            if not agreement(kind, value, length, op, donor)["three"]:
                code = [*code[:2], value]
                kinds.add(kind)
        result.append(code)
    if len(kinds) != 1:
        raise ValueError("Expected one failing role")
    return result, next(iter(kinds))


def pattern(d):
    return parse_output(compact(d["geometry"]), "geometry")[0]


def evaluate(ctx, layer, i, items, sig, ref):
    source, grade, row, history, _top, *inputs = items
    if any(source["input"][k] != sig[k] for k in parent.ARCHIVES):
        raise ValueError("Not the same AA data")
    if source["reason"] != "value":
        return {"kind": "excluded"}
    if parent.evaluate(items[1:], sig, ref)["reason"] != "value":
        raise ValueError("Selection drift")
    _, obj, orig, codes = draw.inputs(inputs, sig)
    old_proof = (
        history["proof"][inputs[0]["owners"]["coupled_image"]]
        if row["same"]
        else grade["proof"]["a"]
    )
    trace = old_proof["initial"]["correspondence"]
    gt = audit.reference(ref)
    truth = audit.expected(*gt)
    correct, kind = repair(codes, trace, truth)
    expected = audit.score(truth, obj["stitches"], expand(obj, correct), trace)["all"]
    if not expected["full_rule"] or (
        source[kind] != sum(a != b for a, b in zip(codes, correct, strict=True))
    ):
        raise ValueError("Failed substitution")
    original = orig["drawing"] if row["same"] else row["a"]["drawing"]
    choices = {**inputs[1], "rules": {**inputs[1]["rules"], "aligned": correct}}
    hypothetical = draw.generate(ctx, layer, i, [inputs[0], choices, *inputs[2:]], sig)
    late_record = {
        "drawing": original,
        **draw.prior.exe.legacy.transfer(
            original, {"rules": {}, "solutions": {}}, {"a": correct}
        ),
    }
    early_record = (
        {**hypothetical["h"], "drawing": orig["drawing"]}
        if hypothetical["same"]
        else hypothetical["a"]
    )
    pfree = parse_output(compact(obj), "geometry")[0]
    p = pattern(original)
    data = {
        "kind": kind,
        "changed": source[kind],
        "original": grade["scores"]["aa"]["final"],
        "commands": correct,
    }
    for k, record in (("late", late_record), ("early", early_record)):
        d = record["drawing"]
        shift = peak = 0
        if d["status"] == "ok":
            q = pattern(d)
            shift = round(1000 * audit.displacement(pfree, q))
            peak = round(1000 * audit.displacement(p, q))
        scores, proof = old.assess(
            {**record, "peak_from_free_um": shift},
            ("aa",),
            {"a": correct},
            ref,
            gt,
            grade["exact"],
            pfree,
        )
        same = int(proof.get("initial", {}).get("correspondence") == trace)
        if k == "late" and (not same or peak or not scores["aa"]["raw"]["full_rule"]):
            raise ValueError("Late no longer has original addresses")
        data[k] = {
            "projection": record,
            "proof": proof,
            "scores": scores["aa"],
            "same": same,
            "motion_um": peak,
        }
    return data


def tables(rows):
    scores = []
    actions = []
    for g, n in (("all", 54), ("gather", 43), ("ease", 11)):
        part = [
            r
            for r in rows
            if r["kind"] == g or (g == "all" and r["kind"] != "excluded")
        ]
        if len(part) != n:
            raise ValueError("Selected cohort drift")
        for k in ("original", "late", "early"):
            seq = [
                r["original"] if k == "original" else r[k]["scores"]["final"]
                for r in part
            ]
            out = {
                "group": g,
                "arm": k,
                "n": n,
                "changed_commands": sum(r["changed"] for r in part),
            }
            for m in (
                "generation_rejected",
                "solver_failed",
                "relation_rejected",
                "valid",
                "complete",
                "t1_fail",
                "full_rule",
                "t2",
                "strict",
                "self_pass",
                "verified",
                "joint",
                "iou_ppm",
                "f1_ppm",
                "cd_um",
            ):
                out[m] = sum(v[m] for v in seq)
                if m in ("iou_ppm", "f1_ppm", "cd_um"):
                    out[m] = round(out[m] / n)
            out["peak_um"] = max(v["peak_um"] for v in seq)
            scores.append(out)
        for flag in (0, 1):
            block = [r for r in part if r["early"]["same"] == flag]
            diffs = [
                r["early"]["scores"]["final"]["joint"]
                - r["late"]["scores"]["final"]["joint"]
                for r in block
            ]
            actions.append(
                {
                    "group": g,
                    "same": flag,
                    "n": len(block),
                    "gain": diffs.count(1),
                    "loss": diffs.count(-1),
                    "both": sum(
                        r["early"]["scores"]["final"]["joint"]
                        * r["late"]["scores"]["final"]["joint"]
                        for r in block
                    ),
                    "over_10": sum(r["early"]["motion_um"] > 10000 for r in block),
                    "max_um": max((r["early"]["motion_um"] for r in block), default=0),
                }
            )
    return {"amount_oracle_scores.csv": scores, "amount_oracle_pairs.csv": actions}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_dir,
    trained,
    root,
    paired,
    refs,
    full,
    published,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = read(root / draw.STUDY / "protocol.json")
    previous = read(root / parent.STUDY / "protocol.json")
    weights = [
        digest(p / "done.json") for p in (plain, relations, fit, prior_dir, trained)
    ]
    if (
        weights != src["weights"]
        or src["code"] != digest(Path(draw.__file__))
        or previous["code"] != digest(Path(parent.__file__))
        or previous["refs"] != digest(refs)
        or previous["paired"] != digest(paired / "paired.json")
        or previous["paired"] != src["paired"]
        or src["fit"] != digest(root / draw.train.STUDY / "full/done.json")
    ):
        raise ValueError("Parent drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": src["paired"],
        "refs": previous["refs"],
        "weights": weights,
        "fit": src["fit"],
        "modules": [
            digest(Path(m.__file__))
            for m in (draw, old, parent, store, draw.train, draw.train.corner)
        ],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "score_stitch_program",
                "score_rule_recovery",
                "solve_local_seam_graph",
                "transfer_typed_links",
                "draw_panel_vectors",
                "run_free_boundary",
            )
        ),
    }
    ctx = draw.prior.model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    layer = draw.train.load(root, prior_dir)["coupled"]
    pop = store.old.cohort(paired, refs)

    def process(i, items, sig):
        return evaluate(ctx, layer, i, items, sig, pop[i - 1])

    if not full:
        idx = {k: store.old.bind(root / k, h) for k, h in ARCHIVES.items()}
        for i in range(1, 501):
            if (
                store.old.checked(root / parent.STUDY, idx[parent.STUDY], i)["reason"]
                == "value"
            ):
                items = [store.old.checked(root / k, v, i) for k, v in idx.items()]
                sig = {k: v[f"case_{i:03d}.json"] for k, v in idx.items()}
                sample = process(i, items, sig)
                print("selected", i, digest_text(compact(sample)), flush=True)
                break
    else:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


def digest_text(s):
    import hashlib

    return hashlib.sha256(s.encode()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_dir",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(name, type=Path)
    for flag in ("full", "published"):
        p.add_argument("--" + flag, action="store_true")
    run(**vars(p.parse_args()))
