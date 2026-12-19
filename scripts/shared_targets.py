"""Count identical reference requests across independently generated 8B drawings."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired8_transfer import load_sources, parse_output, private, reconstruct, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from score_rule_recovery import agreement, expected
from seam_fragments import signature
from solve_local_seam_graph import residual

PLAN = Path("docs/shared-targets.md")
METHODS = {
    "G": ("geometry", "procedure"),
    "H": ("geometry", "equal"),
    "E": ("program", "emitted"),
    "P": ("program", "procedure"),
    "Q": ("program", "equal"),
}
STAGES = ("missing", "remap", "length", "role", "amount", "own", "pass")
GROUPS = ("all", "seam_equal", "ease", "gather", "nonmodal")
PARTS = ("both", "geometry", "program", "neither")


def request(label, link, stitch):
    kind, donor, value, _ = label
    if kind != link["type"] or donor not in pair(*link["gt"]):
        raise ValueError("Inconsistent transfer")
    a, b = stitch.a, stitch.b
    if tuple(link["gt"][0]) != donor:
        a, b = b, a
    return [kind, a, b] if kind == "seam_equal" else [kind, a, b, value]


def stage(v):
    if not v:
        return "missing"
    for k in STAGES[1:-1]:
        if not v[k]:
            return k
    return "pass"


def evaluate(p, drawing, proof, policy, grade, labels):
    if (
        grade["n_gt"] != len(labels)
        or grade["relation_rejected"]
        or grade["solver_failed"]
    ):
        raise ValueError("Unexpected grading condition")
    if p is None:
        if not grade["generation_rejected"] or proof or "invalid" not in drawing:
            raise ValueError("Different rejection")
        return {}
    projected, ops = reconstruct(p, drawing["variants"], policy)
    proposed = {pair(*op[1:3]): op for op in ops}
    post = proof["post"][policy]
    if "owner" in post:
        post = proof["post"][post["owner"]]
    if len(proposed) != len(ops) or len(ops) != len(p.stitches):
        raise ValueError("Nonunique predictions")
    result = {}
    counts = Counter()
    for j, (stitch, link, after) in enumerate(
        zip(p.stitches, proof["initial"], post["correspondence"], strict=True)
    ):
        if link["stitch"] != j or after["stitch"] != j:
            raise ValueError("Stitch order")
        op = proposed.pop(pair(stitch.a, stitch.b))
        own = residual(projected, op) <= 3
        counts["own_bad"] += not own
        if link["gt"] is None:
            continue
        key = pair(*link["gt"])
        if key in result or link["source"] != "gt_match":
            raise ValueError("Invalid initial reference")
        label = labels[key]
        ref = request(label, link, stitch)
        hit = agreement(label[0], label[2], label[3], op, tuple(ref[1]))
        same = link["gt"] == after["gt"]
        fixed = residual(projected, ref) <= 3
        v = {
            "remap": same,
            "raw": residual(p, ref) <= 3,
            "length": fixed,
            "role": bool(hit.get("side")),
            "amount": bool(hit.get("three")),
            "own": own,
        }
        result[key] = v
        counts.update(
            matched=1,
            correct=v["amount"],
            over=int(not fixed),
            kind=int(bool(hit.get("kind"))),
            side=v["role"],
            lost=int(after["gt"] is None),
            reassigned=int(not same and after["gt"] is not None),
        )
    for field in (
        "matched",
        "correct",
        "over",
        "side",
        "kind",
        "lost",
        "reassigned",
        "own_bad",
    ):
        if grade[field] != counts[field]:
            raise ValueError(f"Mismatch in {field}")
    return result


def scope(t, group):
    return (
        group == "all" or group == t["kind"] or (group == "nonmodal" and t["nonmodal"])
    )


def physical(v):
    return bool(v and v["remap"] and v["length"])


def strict(v):
    return stage(v) == "pass"


def inventory(targets, group):
    g = [t for t in targets if scope(t, group)]
    counts = Counter(
        PARTS[2 * int(not bool(t["G"])) + int(not bool(t["E"]))] for t in g
    )
    return {"group": group, "n": len(g), **{k: counts[k] for k in PARTS}}


def summary(targets, m, group):
    requests = [t[m] for t in targets if scope(t, group)]
    g = [v for v in requests if v]
    counts = Counter(stage(v) for v in requests)
    return {
        "method": m,
        "group": group,
        "n": len(requests),
        "matched": len(g),
        "raw": sum(v["raw"] for v in g),
        "fixed": sum(v["length"] for v in g),
        "repair": sum(not v["raw"] and v["length"] for v in g),
        "harm": sum(v["raw"] and not v["length"] for v in g),
        "remap_given_fixed": sum(v["length"] and not v["remap"] for v in g),
        "stable_length": sum(physical(v) for v in g),
        "instruction": sum(v["amount"] for v in g),
        **{k: counts[k] for k in STAGES},
    }


def contrast(rows, control, fn, subset, weights):
    def vector(row):
        vals = np.zeros(6, dtype=np.int64)
        if subset == "complete" and not row["complete"]:
            return vals
        for t in row["targets"]:
            a, b = t["E"], t[control]
            if subset != "all" and not (a and b):
                continue
            vals[0] += 1
            if a and b:
                vals[1] += 1
            if fn(a) != fn(b):
                vals[(2 if a and b else 4) + int(fn(b))] += 1
        return vals

    mat = np.array([vector(row) for row in rows])
    n, shared, gain, loss, only_a, only_b = map(int, mat.sum(0))
    diff = gain - loss + only_a - only_b
    samples = weights @ np.column_stack(
        (mat[:, 0], mat[:, 2] - mat[:, 3] + mat[:, 4] - mat[:, 5])
    ).astype(float)
    samples = samples[samples[:, 0] > 0]
    if not n or len(samples) != len(weights):
        raise ValueError("Empty sample")
    lo, hi = np.percentile(100 * samples[:, 1] / samples[:, 0], [2.5, 97.5])
    return {
        "control": control,
        "metric": fn.__name__,
        "subset": subset,
        "n": n,
        "common": shared,
        "gain": gain,
        "loss": loss,
        "exclusive_emitted": only_a,
        "exclusive_control": only_b,
        "delta": diff,
        "points": round(100 * diff / n, 4),
        "lower": round(float(lo), 4),
        "upper": round(float(hi), 4),
    }


def tables(rows):
    targets = [t for r in rows for t in r["targets"]]
    if len(targets) != 14266 or sum(r["complete"] for r in rows) != 113:
        raise ValueError("Changed cohort")
    rng = np.random.default_rng(1212)
    weights = rng.multinomial(
        len(rows), np.full(len(rows), 1 / len(rows)), size=10000
    ).astype(float)
    return {
        "shared_inventory.csv": [inventory(targets, g) for g in GROUPS],
        "shared_seams.csv": [summary(targets, m, g) for m in METHODS for g in GROUPS],
        "shared_contrasts.csv": [
            contrast(rows, m, f, sub, weights)
            for m in ("G", "P", "Q")
            for f in (physical, strict)
            for sub in ("all", "common", "complete")
        ],
    }


def run(val, adr, refs, root, first, published):
    private(root)
    hashes, get, raw, cases, texts, truth = load_sources(val, adr, refs)
    out = root / "shared_targets"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "helpers": signature(
            (
                "paired8_transfer",
                "paired_program_peers",
                "score_rule_recovery",
                "score_stitch_program",
                "grade_stitch_addresses",
                "repair_rectangular_panels",
                "project_stitch_addresses",
                "score_coupled_images",
                "draw_port_stream",
            )
        ),
    }

    def one(i, name):
        draw, grade, checks = get(i)
        case = cases[i - 1]
        ref = truth[i - 1]
        if any(case[k] != ref[k] for k in ("design_id", "garment_id", "images")):
            raise ValueError("Different input")
        labels = expected(*reference(ref))
        states = {}
        complete = True
        for arm in ("geometry", "program"):
            item = draw["drawings"][arm]
            p = None if "invalid" in item else parse_output(texts[arm][i - 1], arm)[0]
            for m, (key, policy) in METHODS.items():
                if key == arm:
                    score = grade["results"][arm + "_" + policy]
                    hits = states[m] = evaluate(
                        p, item, grade["proof"][arm], policy, score, labels
                    )
                    matched = (
                        p is not None
                        and len(hits) == len(labels) == len(p.stitches) > 0
                    )
                    if matched != bool(score["complete"]) or matched != bool(
                        int(raw[i, arm]["complete"])
                    ):
                        raise ValueError("Changed completeness")
                    complete = complete and matched
        targets = []
        for key, (kind, _, value, _) in sorted(labels.items()):
            targets.append(
                {
                    "ref": key,
                    "kind": kind,
                    "nonmodal": kind == "gather" and abs(value - 1.1) > 1e-6,
                    **{m: states[m].get(key) for m in METHODS},
                }
            )
        return {"input": checks, "complete": complete, "targets": targets}

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
