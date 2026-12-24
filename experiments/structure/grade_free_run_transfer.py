"""Regrade generated boundary edits without changing the original edge matcher."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit as postcheck
from score_coupled_images import cohort, displacement
from score_stitch_program import matched_ops, reference
from screen_panel_edits import keys
from solve_local_seam_graph import residual

from experiments.structure import audit_vector_intervals as prev
from experiments.structure import predict_free_run_transfer as src
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact, expand

SPEC = src.SPEC
STUDY = "grade_free_run_transfer"
BASE = "7017d698727638eca5d1333000f051380f5c8591ca08874c1febdb8897faad3c"
FIELDS = (
    "complete",
    "verified",
    "joint",
    "signed_verified",
    "signed_joint",
    "t2",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
MODES = ("vector", *src.MODES)
TAGS = ("all", "unseen", "novel", "edges")
STATUS = ("rejected", "order", "panels", "presence", "same", "proposed")
SKIPS = ("metadata", "guard", "unsafe")


def evaluate(p, q, obj, codes, patches, target):
    x, y = [src.alg.rebuild(z, patches) for z in (p, q)]
    gt, truth = target
    rewritten = {
        **obj,
        "stitches": [[list(s.a), list(s.b), int(s.flip)] for s in x.stitches],
    }
    before = expand(obj, codes)
    after = expand(rewritten, codes)
    if displacement(x, y) > 10.00001 or any(src.alg.failures(z) for z in (x, y)):
        raise ValueError("Unsafe change")
    for a, b in zip(before, after, strict=True):
        if residual(p, a) != residual(x, b) or residual(q, a) != residual(y, b):
            raise ValueError("Changed requests")
    g, info = intent_transfer(x, gt, truth)
    ops = matched_ops(g)
    report, _, seen = prev.inspect(y, g)
    post, _ = postcheck(y, gt, truth, info["per_stitch"])
    full = int(0 < len(ops) == len(x.stitches) == len(gt.stitches))
    t2 = int(bool(ops) and set(keys(after)) == seen and t2_from_report(report))
    valid = int(
        full
        and t2
        and all(residual(y, s) <= 3 for s in ops)
        and post["post_directed"]
        and post["same_match"] == len(ops)
    )
    entry = prev.assignments(x, gt)["original"]
    final = prev.assignments(y, gt)["original"] if full else None
    result = prev.grade(x, y, rewritten, codes, gt, truth, entry, final)
    if full != result["complete"] or valid != result["verified"] or info["n_declared"]:
        raise ValueError("Original grader disagrees")
    return {
        **{k: result[k] for k in FIELDS[:5]},
        "t2": t2,
        "t1_fail": 0,
        "iou_ppm": post["iou_ppm"],
        "f1_ppm": post["f1_ppm"],
    }


def join(raw, draw, ease, initial, grades, ref, signature):
    if (
        raw["input"] != signature
        or ease["input"][1] != signature
        or grades["input"][0] != signature
    ):
        raise ValueError("Wrong drawing")
    s = initial["scores"]["original"]
    old = grades["scores"]["joint"]
    if any(s[k] != old[k] for k in ("verified", "complete")):
        raise ValueError("Wrong initial scores")
    base = {k: (s if k in s else old)[k] for k in FIELDS}
    scores = {"vector": base}
    events = {}
    cache = {}
    ctx = None
    for m in src.MODES:
        v = raw["responses"][m]
        patches = v["patches"]
        if (
            len(patches) + sum(v["skips"].values()) != len(v["requests"])
            or v["peak_um"] > 3000
        ):
            raise ValueError("Broken patch record")
        events[m] = {
            "reason": v["reason"],
            "requested": len(v["requests"]),
            "accepted": len(patches),
            **{k: v["skips"].get(k, 0) for k in SKIPS},
            "peak_um": v["peak_um"],
        }
        key = compact(patches)
        if not patches:
            scores[m] = base
        else:
            if ctx is None:
                ctx = (src.vector(draw), reference(ref))
            if key not in cache:
                cache[key] = evaluate(
                    *ctx[0], ease["policies"]["interval"], patches, ctx[1]
                )
            scores[m] = cache[key]
    return {"scores": scores, "events": events, **{k: initial[k] for k in TAGS[1:]}}


def tables(rows):
    totals = []
    crossings = []
    stages = []
    for tag, n in zip(TAGS, (500, 111, 42, 10), strict=True):
        seq = [r for r in rows if tag == "all" or r[tag]]
        if len(seq) != n:
            raise ValueError("Wrong population")
        for m in MODES:
            values = {k: sum(r["scores"][m][k] for r in seq) for k in FIELDS}
            for k in FIELDS[-2:]:
                values[k] = round(values[k] / n)
            totals.append({"subset": tag, "method": m, "n": n, **values})
            if m == "vector":
                continue
            e = [r["events"][m] for r in seq]
            stages.append(
                {
                    "subset": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(v["reason"] == k for v in e) for k in STATUS},
                    "changed": sum(v["accepted"] > 0 for v in e),
                    **{
                        k: sum(v[k] for v in e)
                        for k in ("requested", "accepted", *SKIPS)
                    },
                    "peak_um": max(v["peak_um"] for v in e),
                }
            )
        for m, c in [
            *((k, "vector") for k in src.MODES),
            ("geometry", "uniform"),
            ("geometry", "shift"),
        ]:
            for f in FIELDS:
                diff = [r["scores"][m][f] - r["scores"][c][f] for r in seq]
                crossings.append(
                    {
                        "subset": tag,
                        "method": m,
                        "control": c,
                        "metric": f,
                        "up": sum(x > 0 for x in diff),
                        "down": sum(x < 0 for x in diff),
                        "delta_ppm": round(
                            sum(diff) * (1 if f.endswith("_ppm") else 1e6) / n
                        ),
                    }
                )
    return {
        "free_run_transfer.csv": totals,
        "free_run_stages.csv": stages,
        "free_run_changes.csv": crossings,
    }


old = prev.old
ARCHIVES = {
    src.STUDY: "335819ab953db767765a393bf4bcd5968ea8878dbe06cd08af09be8e59e745b1",
    "draw": src.prior.DRAW,
    "joint_ease": src.prior.RULE,
    prev.STUDY: BASE,
    "garments": old.VECTOR,
}


def run(root, paired, refs, published):
    private(root)
    archives = [(root / d, old.src.orig.bind(root / d, h)) for d, h in ARCHIVES.items()]
    if (
        digest(paired / "geometry.val.jsonl") != old.src.IMAGES
        or digest(refs) != read(root / old.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Changed split")
    if read(root / src.STUDY / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Wrong plan")
    targets = cohort(paired, refs)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "refs": digest(refs),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            old.base.check(out, part)
        if part == "all":
            old.base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            payload = join(
                *[checked(d, ff, i) for d, ff in archives],
                targets[i - 1],
                archives[1][1][f.name],
            )
            obj = {"rank": i, "source": digest(out / "protocol.json"), **payload}
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Changed grade")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 100 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        old.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
