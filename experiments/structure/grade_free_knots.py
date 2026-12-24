"""Score the preserved-corner predictions under the original independent evaluator."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference

from experiments.structure import grade_free_run_transfer as prev
from experiments.structure import predict_free_knots as src
from sewable.gen.stitch_program import compact

SPEC = src.SPEC
STUDY = "grade_free_knots"
old = prev.old
ARCHIVES = {
    src.STUDY: "1f25d0ab781851b9a7b3cb0389e5d1fa07013225e9bfe4c0acbcbd6092fe2e1e",
    "draw": src.src.prior.DRAW,
    "joint_ease": src.src.prior.RULE,
    prev.STUDY: "7ea19c3fc6b3c903a2e328eae468480aa6a491b7eaa62407b6be154d2b9982f8",
    prev.prev.STUDY: prev.BASE,
}
FIELDS = prev.FIELDS
MODES = ("vector", "refit", *src.MODES)


def join(raw, draw, ease, prior, runs, ref, signature):
    if (
        raw["input"] != signature
        or ease["input"][1] != signature
        or raw["requests"] != prior["events"]["geometry"]["requested"]
    ):
        raise ValueError("Wrong drawing")
    base = prior["scores"]["vector"]
    scores = {"vector": base, "refit": prior["scores"]["geometry"]}
    events = {}
    cache = {}
    ctx = None
    for m in src.MODES:
        v = raw["responses"][m]
        patches = v["patches"]
        if (
            v["accepted"] + sum(v["skips"].values()) != raw["requests"]
            or v["peak_um"] > 3000
            or v["added"] != sum(len(z) - 1 for _, _, z in patches)
        ):
            raise ValueError("Wrong patch")
        events[m] = {k: v[k] for k in ("accepted", "added", "peak_um")}
        events[m].update(
            {k: v["skips"].get(k, 0) for k in ("merge", "guard", "unsafe")}
        )
        key = compact(patches)
        if not patches:
            scores[m] = base
        else:
            if ctx is None:
                ctx = (src.src.vector(draw), reference(ref))
            if key not in cache:
                cache[key] = prev.evaluate(
                    *ctx[0], ease["policies"]["interval"], patches, ctx[1]
                )
            scores[m] = cache[key]
    gain = int(
        runs["scores"]["runs"]["signed_verified"] and not base["signed_verified"]
    )
    return {
        "scores": scores,
        "events": events,
        "gain": gain,
        **{k: prior[k] for k in prev.TAGS[1:]},
    }


def tables(rows):
    totals = []
    crossings = []
    stages = []
    for tag, n in zip((*prev.TAGS, "gain"), (500, 111, 42, 10, 14), strict=True):
        seq = [r for r in rows if tag == "all" or r[tag]]
        if len(seq) != n:
            raise ValueError("Wrong population")
        for m in MODES:
            values = {k: sum(r["scores"][m][k] for r in seq) for k in FIELDS}
            for k in FIELDS[-2:]:
                values[k] = round(values[k] / n)
            totals.append({"subset": tag, "method": m, "n": n, **values})
            if m not in src.MODES:
                continue
            e = [r["events"][m] for r in seq]
            stages.append(
                {
                    "subset": tag,
                    "method": m,
                    "n": n,
                    "changed": sum(v["accepted"] > 0 for v in e),
                    **{
                        k: sum(v[k] for v in e)
                        for k in ("merge", "guard", "unsafe", "accepted", "added")
                    },
                    "peak_um": max(v["peak_um"] for v in e),
                }
            )
        for c in ("vector", "refit", "uniform", "longest"):
            for f in FIELDS:
                diff = [r["scores"]["donor"][f] - r["scores"][c][f] for r in seq]
                crossings.append(
                    {
                        "subset": tag,
                        "method": "donor",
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
        "free_knots.csv": totals,
        "free_knot_stages.csv": stages,
        "free_knot_changes.csv": crossings,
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
