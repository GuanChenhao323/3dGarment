"""Independent correspondence for the archived enlarged late intervention."""

import argparse
from functools import lru_cache
from pathlib import Path

from grade_stitch_vertex import as_trace
from run_free_boundary import mapping_of
from score_stitch_program import reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import radius_score as score
from experiments.structure import timing_radius as radius
from experiments.structure import timing_rematch as src
from sewable.gen.stitch_program import compact

STUDY = "radius_rematch"
SPEC = Path("docs/radius-rematch.md")
ARCHIVES = {
    src.STUDY: "f182b8c10b28c88402fcec81788f05a7e2baf8d78fe57453e93d8e19281c3327",
    radius.STUDY: "cf9f644ba9acf8ac6825001bdf0ad806ae7857473e41db1a5392f668b0cafacc",
    src.src.STUDY: src.ARCHIVES[src.src.STUDY],
}
ARMS = ("late", "wide", "full")


def evaluate(items, sig, ref, pilot):
    prior, w, row = items
    if (
        prior["input"][0] != sig[2]
        or w["input"][1] != sig[2]
        or not prior["eligible"] == row["eligible"] == w["eligible"]
    ):
        raise ValueError("Wrong parent")
    if not row["eligible"]:
        return {"eligible": 0}
    if prior["gain"] != w["gain"] or prior["miss"] != w["miss"]:
        raise ValueError("Changed group")
    scores = {k: prior["scores"][k] for k in ("late", "full")}
    t = src.src.entry(row, "late")
    sol = w["solution"]
    changed = int(sol != t["solution"])
    proof = {}
    if changed or pilot:
        gt = reference(ref)
        d = t["drawing"]
        obj = d["geometry"]
        decl = row["rules"]["full"]
        base, tr, p = score.neutral.initial(d, *gt, None)
        if compact(tr) != compact(prior["proof"][prior["owners"]["late"]]["initial"]):
            raise ValueError("Initial match changed")
        trace = as_trace(tr)
        ctx = mapping_of(p, ref, trace)

        @lru_cache(maxsize=1)
        def initial():
            return model.match.assignments(p, gt[0])["original"]

        def replay(s, k, limit):
            q = model.match.restore(p, **s["step"])
            z, detail = score.geometry(p, q, trace, base, ctx, 1, limit)
            r = score.attach(p, q, obj, decl, gt, trace, z, initial)
            fixed = w["scores"][k]
            if fixed["length"] != r["self_pass"] or fixed["cut"] != r["t1_fail"]:
                raise ValueError("Fixed check changed")
            return {**r, "ready": fixed["ready"]}, detail

        before, _ = replay(t["solution"], "late", 10)
        if before != scores["late"]:
            raise ValueError("Original grade changed")
        if changed:
            scores["wide"], proof = replay(sol, "wide", w["radius"])
    if not changed:
        scores["wide"] = scores["late"]
    if any(
        scores["wide"][k] != scores["late"][k]
        for k in ("complete", "full_rule", "matched")
    ):
        raise ValueError("Different initial interpretation")
    return {
        "eligible": 1,
        "scores": scores,
        "proof": proof,
        "changed": changed,
        **{f: prior[f] for f in ("gain", "image", "miss")},
        "shared": int(w["gain"] and scores["wide"]["ready"]),
    }


def paired(sub, a, b, head):
    out = {**head, "a": a, "b": b}
    for k in src.BINARY:
        delta = [r[a][k] - r[b][k] for r in sub]
        out[k + "_gain"] = delta.count(1)
        out[k + "_loss"] = delta.count(-1)
    for k in ("signed_verified", "signed_joint"):
        for key, x, y in (("gain", a, b), ("loss", b, a)):
            out[k + "_" + key + "_other_incomplete"] = sum(
                r[x][k] and not r[y]["complete"] for r in sub
            )
    return out


def tables(rows):
    totals = []
    pairs = []
    cross = []
    for group, n in (
        ("eligible", 177),
        ("miss", 59),
        ("image", 4),
        ("gain", 57),
        ("shared", 48),
    ):
        sub = [r["scores"] for r in rows if r.get(group)]
        if len(sub) != n:
            raise ValueError("Changed denominator")
        head = {"group": group, "n": n}
        for k in ARMS:
            items = [r[k] for r in sub]
            stages = [src.reason(t) for t in items]
            totals.append(
                {
                    **head,
                    "arm": k,
                    **{f: sum(t[f] for t in items) for f in src.BINARY},
                    **{f: round(sum(t[f] for t in items) / n) for f in src.MEANS},
                    **{"first_" + f: stages.count(f) for f in src.STAGES},
                }
            )
        for a, b in (("wide", "late"), ("full", "wide")):
            pairs.append(paired(sub, a, b, head))
        for f in ("complete", "signed_verified", "signed_joint"):
            cross.append(
                {
                    **head,
                    "metric": f,
                    **{
                        f"full{x}_wide{y}": sum(
                            t["full"][f] == x and t["wide"][f] == y for t in sub
                        )
                        for x in (0, 1)
                        for y in (0, 1)
                    },
                }
            )
    return {
        "radius_rematch.csv": totals,
        "radius_rematch_pairs.csv": pairs,
        "radius_rematch_cross.csv": cross,
    }


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "grader": old.digest(Path(radius.__file__)),
        "match": old.digest(Path(model.match.__file__)),
        "score": old.digest(Path(score.__file__)),
        "helpers": model.signature(
            (
                "grade_neutral_joint",
                "grade_redraw",
                "run_free_boundary",
                "audit_joint_ease",
                "score_rule_recovery",
                "summarize_visual_mates",
            )
        ),
        "source": old.digest(Path(src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
