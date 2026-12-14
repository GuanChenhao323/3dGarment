"""Check semantic recovery, self-execution and independent garment validity separately."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_added_ease import measure
from grade_port_stream import RULES, evaluate
from local_ease_graph import METHODS
from predict_stitch_program import digest, record_json
from score_contact_counts import joined, sources
from score_coupled_images import displacement
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand

ARMS = ("original", *METHODS)
STAGES = ("attach", "execute")


def metrics(ev, z, q, ops):
    a = measure(ev, z)
    own = int(bool(ops) and q is not None and all(residual(q, t) <= 3 for t in ops))
    ease = z["ease"]["target"]
    return dict(
        **a,
        **{k: ev[k] for k in ("generation_rejected", "fixed", "harmed", "strict")},
        self=own,
        self_verified=own * a["verified"],
        self_joint=own * a["joint"],
        has_ease=int(ease > 0),
        added=int(a["ease_pred"] > 0),
        missing_ease_only=int(
            ease > 0
            and a["complete"]
            and a["amount"] - z["ease"]["three"] + ease == z["all"]["target"]
            and not a["full_rule"]
        ),
        equal_error=int(z["seam_equal"]["target"] > z["seam_equal"]["three"]),
        gather_error=int(z["gather"]["target"] > z["gather"]["three"]),
        ease_error=int(ease > z["ease"]["three"]),
    )


def verify(d, g, ref, result):
    gt = reference(ref)
    truth = expected(*gt)
    ev = g["scores"]["learned"]
    e = d["entry"]
    if not result:
        if not ev["generation_rejected"] or e["status"] == "ok":
            raise ValueError("Missing drawing")
        v = metrics(ev, score(truth, [], [], []), None, [])
        return {m: dict.fromkeys(STAGES, v) for m in ARMS}, {}
    owner = e["owners"]["learned"]
    draft = e["drafts"][owner]
    obj = draft["geometry"]
    p, _, err = parse_output(compact(obj), "geometry")
    if err:
        raise ValueError("Invalid draft")
    before = e["steps"][owner]
    old = e["rules"]["learned"]
    tr = g["proof"][owner]["initial"]
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    proof = {}
    values = {}
    cache = {}

    def execute(path, m):
        key = compact(path)
        if key not in cache:
            if path == before:
                v = ev
            else:
                raw, trace = evaluate(
                    ref,
                    target,
                    gt,
                    {"drawing": draft, "solutions": dict.fromkeys(RULES, path)},
                    g["signed"],
                )
                if compact(trace["initial"]) != compact(tr):
                    raise ValueError("Initial correspondence changed")
                v = raw[RULES[0]]
                proof[m] = trace[RULES[0]]
            q = restore(p, **path["step"]) if v["valid"] else None
            if q is not None and (
                displacement(p, q) > 10.00001
                or sum(residual(q, t) > 3 for t in tr["ops"]) != v["over"]
            ):
                raise ValueError("Bad displacement or residuals")
            cache[key] = v, q
        return cache[key]

    base, q = execute(before, "original")
    rules = {"original": old, **result["rules"]}
    for m in ARMS:
        codes = rules[m]
        if any(
            a != b and (a or not b or b[0] != "ease")
            for a, b in zip(old, codes, strict=True)
        ):
            raise ValueError("Changed gather")
        ops = expand(obj, codes)
        z = score(truth, obj["stitches"], ops, tr["correspondence"])
        alias = "original" if m == "original" else result["alias"][m]
        if rules[alias] != codes or z["all"]["complete"] != base["complete"]:
            raise ValueError("Changed alias or match")
        path = before if alias == "original" else result["steps"][alias]
        v, after = execute(path, m)
        values[m] = {
            "attach": metrics(base, z, q, ops),
            "execute": metrics(v, z, after, ops),
        }
    return values, proof


def assess(job):
    i, g, d, ref, graded, plan, t, add, stamp = job
    vs, proof = verify(d, graded.get("proof") or g, ref, add["result"])
    base = vs["original"]["execute"]
    prev = t["methods"]["guided"]["learned"]
    if any(base[k] != v for k, v in prev.items()) or g["support"] != t["support"]:
        raise ValueError("Different baseline")
    tags = ["all", g["support"]]
    if base["verified"] and not base["full_rule"]:
        tags.append("gap")
    if plan["metrics"]["guided"]["graph"] and not plan["metrics"]["original"]["graph"]:
        tags.append("gain")
    if base["verified"]:
        tags.append("verified")
    if base["complete"]:
        tags.append("complete")
    if add["result"] and not add["result"]["freq"]:
        tags.append("novel_prediction")
    return {"rank": i, "source": stamp, "tags": tags, "scores": vs, "proof": proof}


def tables(rows):
    scores = []
    pairs = []
    for tag in sorted({k for r in rows for k in r["tags"]}):
        group = [r["scores"] for r in rows if tag in r["tags"]]
        n = len(group)
        for m in ARMS:
            for stage in STAGES:
                v = [r[m][stage] for r in group]
                sums = {k: sum(x[k] for x in v) for k in v[0]}
                for k in ("iou_ppm", "f1_ppm"):
                    sums[k] = round(sums[k] / n)
                scores.append(dict(support=tag, method=m, stage=stage, n=n, **sums))
        for a, b in [
            *((m, "original") for m in METHODS),
            *(("program", m) for m in METHODS if m != "program"),
        ]:
            for k in (
                "verified",
                "self",
                "self_verified",
                "self_joint",
                "joint",
                "full_rule",
                "t2",
                "ease_three",
                "over",
                "iou_ppm",
                "f1_ppm",
            ):
                delta = [r[a]["execute"][k] - r[b]["execute"][k] for r in group]
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "control": b,
                        "metric": k,
                        "n": n,
                        "increase": sum(x > 0 for x in delta),
                        "decrease": sum(x < 0 for x in delta),
                        "total": sum(delta),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(
    paired, refs, draw, grade, proposal, graded, struct, previous, extra, out, first
):
    roots, files, hashes, cases = sources(paired, refs, draw, grade, proposal, out)
    gm, gf = inputs(graded, "all", "grade_contact_counts")
    sm, sf = inputs(struct, "all", "score_contact_counts")
    tm, tf = inputs(previous, "all", "grade_terminal_counts")
    em, ef = inputs(extra, "all", "draw_local_ease")
    extra_hashes = [
        digest(f / "all/done.json") for f in (graded, struct, previous, extra)
    ]
    if not (
        gm["sources"] == sm["sources"] == hashes
        and gm["struct"] == extra_hashes[1]
        and tm["sources"][:4] == hashes + extra_hashes[:1]
        and em["draw"] == hashes[2]
    ):
        raise ValueError("Different archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes + extra_hashes,
            "helpers": signature(
                (
                    *gm["helpers"],
                    "grade_added_ease",
                    "score_rule_recovery",
                    "grade_terminal_counts",
                    "local_ease_graph",
                    "grade_contact_counts",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_local_ease")[1]
    output = {}
    rows = []

    def jobs():
        for i in range(113, 121 if first else 501):
            name = f"case_{i:03d}.json"
            if pilot and i <= 120:
                row = checked(out, pilot, i)
                if row["source"] != stamp:
                    raise ValueError("Stale pilot")
                rows.append(row)
                output[name] = pilot[name]
                continue
            _, g, d, ref = joined(i, roots, files, cases)
            add = checked(extra, ef, i)
            if (
                add["source"] != digest(extra / "protocol.json")
                or add["input"] != files[2][name]
            ):
                raise ValueError("Different drawing")
            yield (
                i,
                g,
                d,
                ref,
                checked(graded, gf, i),
                checked(struct, sf, i),
                checked(previous, tf, i),
                add,
                stamp,
            )

    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork")) as pool:
        for r in pool.map(assess, jobs()):
            i = r["rank"]
            name = f"case_{i:03d}.json"
            record_json(out / name, json.loads(compact(r)))
            output[name] = digest(out / name)
            rows.append(r)
            if i % 25 == 0:
                print(i, flush=True)
    finish(out, "first" if first else "all", output, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "draw",
        "grade",
        "proposal",
        "graded",
        "struct",
        "previous",
        "extra",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
