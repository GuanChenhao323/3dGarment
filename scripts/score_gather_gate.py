"""Audit abstentions, full rematching and topology concentration after sealing decisions."""

import argparse
import json
from pathlib import Path

from audit_protected_baselines import FIELDS, combine, paired
from audit_protected_roles import role
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import assess, grade, mapping_of
from score_gather_distribution import TYPES, contrast
from score_modal_gather import split
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_gather_gate import ARMS, gate, selected
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand

BASE = ("equal_count", "median_count")
COMPARE = [(a, b) for a in ARMS for b in BASE] + [("coverage", "majority")]
COUNTS = (
    "proposed",
    "retained",
    "unmatched",
    "false_gather",
    "correct",
    "reverse",
    "removed_false",
    "removed_correct",
    "removed_reverse",
    "removed_unmatched",
    "fixed_here",
    "harmed_here",
    "fixed_else",
    "harmed_else",
)


def changes(ops, truth, ids, kept, before, after):
    ix = {pair(*op[1:3]): i for i, op in enumerate(truth)}
    if len(ix) != len(truth) or not set(kept) <= set(ids):
        raise ValueError("Invalid addresses")
    affected = set()
    counts = dict.fromkeys(COUNTS, 0)
    counts.update(proposed=len(ids), retained=len(kept))
    for j in ids:
        op = ops[j]
        i = ix.get(pair(*op[1:3]))
        kind = "unmatched" if i is None else role(truth[i], op)
        if j in kept:
            counts[kind] += 1
        else:
            counts["removed_" + ("false" if kind == "false_gather" else kind)] += 1
            if i is not None:
                affected.add(i)
    for k, x, y in (("fixed", before, after), ("harmed", after, before)):
        diff = set(x) - set(y)
        counts[k + "_here"] = len(diff & affected)
        counts[k + "_else"] = len(diff - affected)
    return counts


def evaluate(d, r, raw, s, draw, g, ref, grid):
    cluster = contour_key(*structure(json.loads(ref["geometry_text"])))
    row = combine(raw, s, cluster)
    if (
        len({x["rank"] for x in (d, r, raw, s, draw, g)}) != 1
        or not d["status"] == r["status"] == g["status"] == draw["status"]
    ):
        raise ValueError("Wrong design")
    row.update(
        labels=s["labels"], bad={m: s["bad"][m] for m in BASE}, checks={}, changes={}
    )
    if d["status"] != "ok":
        if (
            g["gates"]
            or g["arms"]
            or g["new"]
            or not row["equal_count"]["generation_rejected"]
        ):
            raise ValueError("Invalid failure")
        for m in ARMS:
            row[m] = row["equal_count"]
            row["bad"][m] = []
            row["changes"][m] = dict.fromkeys(COUNTS, 0)
        return row
    obj = d["geometry"]
    codes = r["program"]
    ops = expand(obj, codes)
    ids = [i for i, t in enumerate(ops) if t[0] == "gather"]
    choices = draw["choices"]
    if ids != [c["index"] for c in choices] or ids != [t["index"] for t in g["gates"]]:
        raise ValueError("Missing proposals")
    for t, c in zip(g["gates"], choices, strict=True):
        chk = gate(t["confidence"], c["length"], grid, c["prob"], c["ids"][0])
        if t != dict(index=c["index"], **chk):
            raise ValueError("Incorrect gate")
    tr = raw["paths"]["trace"]
    truth = tr["oracle"]
    if split(truth) != s["labels"]:
        raise ValueError("Changed independent rules")
    cache = {}
    if g["new"]:
        p = parse_output(compact(obj), "geometry")[0]
        ctx = mapping_of(p, ref, tr)
        initial = failures(p)
    for m in ARMS:
        keep = [t["index"] for t in g["gates"] if t[m]]
        arm = g["arms"][m]
        use = arm["use"]
        if arm["keep"] != keep:
            raise ValueError("Wrong decision")
        if not keep or keep == ids:
            if use != ("median_count" if keep else "equal_count"):
                raise ValueError("Wrong saved control")
            row[m] = s[use]
            row["bad"][m] = s["bad"][use]
        else:
            if use not in g["new"] or g["arms"][use]["keep"] != keep:
                raise ValueError("Wrong mixed path")
            if use not in cache:
                plan, _ = selected(obj, codes, choices, grid, keep)
                new = g["new"][use]
                step = new["refine"]["step"] or new["anchor"]["step"]
                v, q = assess(
                    p, {"status": "ok", "step": step}, tr, raw["plain"]["raw"], initial
                )
                anchor = restore(p, **new["anchor"]["step"])
                missed = [
                    {i for i, op in enumerate(plan) if residual(shape, op) > 3}
                    for shape in (anchor, q)
                ]
                if (
                    not missed[1] <= missed[0]
                    or len(missed[0] - missed[1]) != new["refine"]["count"]
                ):
                    raise ValueError("Lost predicted protection")
                final, proof = grade(q, ctx, tr, v)
                v.update(final)
                v["exact_verified"] = v["verified"] * raw["plain"]["raw"]["exact"]
                cache[use] = (
                    v,
                    [i for i, op in enumerate(truth) if residual(q, op) > 3],
                )
                row["checks"][use] = proof
            row[m], row["bad"][m] = cache[use]
        row["changes"][m] = changes(
            ops, truth, ids, keep, s["bad"]["median_count"], row["bad"][m]
        )
        if row[m]["over"] != len(row["bad"][m]) or row[m]["matched"] != len(truth):
            raise ValueError("Wrong reference counts")
    if set(cache) != set(g["new"]):
        raise ValueError("Unused projection")
    return row


def tables(rows):
    summary, effects, roles = [], [], []
    for tag, subset in groups(rows):
        for m in (*BASE, *ARMS):
            fields = (
                *FIELDS,
                "matched",
                "complete",
                "post_complete",
                "lost",
                "reassigned",
                "t1_fail",
                "fixed",
                "harmed",
            )
            v = {k: sum(r[m][k] for r in subset) for k in fields}
            valid = sum(r[m]["valid"] for r in subset)
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / len(subset))
            cd = round(sum(r[m]["cd_um"] for r in subset) / valid) if valid else ""
            summary.append(
                dict(support=tag, method=m, n=len(subset), valid=valid, cd_um=cd, **v)
            )
            if m in ARMS:
                roles.append(
                    dict(
                        support=tag,
                        method=m,
                        **{k: sum(r["changes"][m][k] for r in subset) for k in COUNTS},
                    )
                )
        for a, b in COMPARE:
            effects.extend(paired(subset, a, b, tag))
    return {
        "summary": summary,
        "contrasts": effects,
        "roles": roles,
        "seams": [contrast(rows, k, a, b) for k in TYPES for a, b in COMPARE],
    }


def run(
    paired_dir,
    refs,
    pred,
    rules,
    base,
    archive,
    draw,
    solved,
    grade0,
    gated,
    out,
    first,
):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    stampfile = gated / ("first.json" if first else "done.json")
    gs = read(stampfile)
    gp = read(gated / "protocol.json")
    sp = read(grade0 / "protocol.json")
    proof = read(grade0 / "all/done.json")
    control = read(archive / "solve/all/done.json")
    sd = read(solved / "done.json")
    dc = read(draw / "done.json")
    ds = read(draw / "protocol.json")
    rs = read(rules / "sealed.json")
    src = read(pred / "sealed.json")
    if (
        gs["source"] != digest(gated / "protocol.json")
        or gp["source"] != digest(solved / "done.json")
        or gp["helpers"] != signature(gp["helpers"])
        or gp["code"] != digest(Path(__file__).with_name("solve_gather_gate.py"))
        or sd["source"] != digest(solved / "protocol.json")
        or read(solved / "protocol.json")["source"] != digest(draw / "done.json")
        or dc["source"] != digest(draw / "protocol.json")
        or ds["source"] != digest(rules / "sealed.json")
        or rs["rules"] != digest(rules / "rules.json")
        or rs["source"] != digest(pred / "sealed.json")
        or src["files"]["draw.json"] != digest(pred / "draw.json")
        or src["paired"] != digest(paired_dir / "paired.json")
        or sp["source"] != sd["source"]
        or proof["source"] != digest(grade0 / "protocol.json")
        or sp["archive"] != digest(archive / "solve/all/done.json")
        or control["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(base / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Different archives")
    cases = cohort(paired_dir, refs)
    drawings, records = read(pred / "draw.json"), read(rules / "rules.json")
    n = 8 if first else 500
    if len(gs["files"]) != n or not len(cases) == len(drawings) == len(records) == 500:
        raise ValueError("Wrong cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": gs["source"],
            "control": digest(grade0 / "all/done.json"),
            "helpers": signature(
                (
                    "audit_protected_baselines",
                    "audit_protected_roles",
                    "score_gather_distribution",
                    "score_modal_gather",
                    "score_coupled_images",
                    "run_free_boundary",
                    "rematch_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "stitch_topology",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(n):
        name = f"case_{i + 1:03d}.json"
        b = archive / "solve" / name
        s = read(grade0 / name)
        sha = digest(gated / name)
        if (
            gs["files"][name] != sha
            or read(gated / name)["source"] != gs["source"]
            or control["files"][name] != digest(b)
            or read(b)["source"][0] != digest(base / name)
            or proof["files"][name] != digest(grade0 / name)
            or s["pred"] != sd["files"][name]
            or s["rank"] != i + 1
            or dc["files"][name] != digest(draw / name)
        ):
            raise ValueError("Stale case")
        dest = out / name
        if not dest.exists():
            v = evaluate(
                drawings[i],
                records[i],
                read(base / name),
                s,
                read(draw / name),
                read(gated / name),
                cases[i],
                ds["grid"],
            )
            v.pop("cluster")
            record_json(dest, json.loads(compact(dict(**v, source=stamp, pred=sha))))
        row = read(dest)
        if row["source"] != stamp or row["pred"] != sha or row["rank"] != i + 1:
            raise ValueError("Wrong result")
        row["cluster"] = contour_key(*structure(json.loads(cases[i]["geometry_text"])))
        rows.append(row)
        files[name] = digest(dest)
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    target = out / part
    target.mkdir(exist_ok=True)
    results = tables(rows)
    for k, v in results.items():
        write(target / (k + ".csv"), v)
    record_json(
        target / "done.json",
        {"source": stamp, "manifest": digest(stampfile), "files": files},
    )
    print("complete", n, {k: len(v) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired_dir",
        "refs",
        "pred",
        "rules",
        "base",
        "archive",
        "draw",
        "solved",
        "grade0",
        "gated",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
