"""Trace failed rest-mesh seams from the same curves into four count schedules."""

import argparse
from collections import Counter
from pathlib import Path

from audit_boundary_lengths import errors, failed
from check_plan_evidence import render
from grade_seam_sampling import read_lengths
from predict_stitch_program import digest, read, record_json

from experiments.structure import tied_answer_transfer as prev
from sewable.gen.stitch_program import compact
from sewable.pipeline.mesh import check_mesh, edge_segment_counts, mesh_pattern
from sewable.pipeline.seam_sampling import mesh_with_counts, plans, sampled

RECEIPT = "811315a270318bc05ba497bb9c2badc9c9e36338d73250fa7bf3953ce613d2c1"
STUDY = "tied_mesh_diagnosis"
REPORT = "tied_mesh_diagnosis.csv"
MODES = ("standard", "program", "curvature", "fine")
store = prev.parent.store.old


def parents(root, paired, refs):
    store.private(root)
    cfg = read(root / prev.parent.STUDY / "protocol.json")
    if cfg["refs"] != digest(refs) or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Changed grading inputs")
    pop = store.cohort(paired, refs)
    hashes = {
        prev.STUDY: RECEIPT,
        prev.parent.STUDY: prev.GRADE,
        prev.parent.draw.STUDY: prev.DRAW,
        prev.BASE: prev.parent.draw.ARCHIVES[prev.BASE],
    }
    locks = {k: store.bind(root / k, h) for k, h in hashes.items()}

    def get(k, i):
        return store.checked(root / k, locks[k], i)

    for i in range(1, 501):
        r = get(prev.STUDY, i)
        if r["input"] != {
            k: d[f"case_{i:03d}.json"] for k, d in locks.items() if k != prev.STUDY
        }:
            raise ValueError("Different archive")

        def restore(arm, i=i):
            trial = get(prev.parent.STUDY, i)["trials"]["tied"]
            ans = get(prev.parent.draw.STUDY, i)["feedback"]["tied"]
            if arm == "aa" and not ans["same"]:
                rec = ans["a"]
                drawing = rec["drawing"]
            else:
                rec = ans["h"]
                drawing = prev.parent.draw.timing.entry(
                    get(prev.BASE, i), "coupled_image"
                )["drawing"]
            score, q, ops, truth = prev.reconstruct(
                drawing, rec, arm[1], pop[i - 1], trial
            )
            expected = trial["scores"][arm]["final"]
            if any(expected[k] != v for k, v in score.items()):
                raise ValueError("Changed outcome")
            return q, ops, truth

        yield i, r["result"], restore


def diagnose(q, ops, truth, baseline):
    schedules = plans(q, ops)
    schedules["fine"] = edge_segment_counts(q, 10)
    exact = {k: q.edge(k).length() for k in schedules["standard"]}
    before = errors(exact, truth)
    if failed(before) or failed(errors(exact, ops)):
        raise ValueError("Parent failed")
    old = set(baseline["bad"])
    issued = set(baseline["own_bad"])
    data = {}
    for mode in MODES:
        counts = schedules[mode]
        m = (
            mesh_pattern(q, 10 if mode == "fine" else 25, True)
            if mode in ("fine", "standard")
            else mesh_with_counts(q, counts, 25, True)
        )
        lines = read_lengths(m)
        if set(lines) != set(counts) or any(
            len(m.edge_vertices[k]) != n + 1
            or abs(lines[k] - sampled(q.edge(k), n)) > 1e-6
            for k, n in counts.items()
        ):
            raise ValueError("Triangulation changed chords")
        vals = errors(lines, truth)
        bad = failed(vals)
        own = failed(errors(lines, ops))
        issues = check_mesh(m, q)
        if mode == "standard" and (bad != old or own != issued or issues):
            raise ValueError("Standard result drift")
        z = Counter()
        for j in sorted(old):
            t = truth[j]
            a, b = map(tuple, t[1:3])
            z[t[0]] += 1
            z["segments_on_failure"] += counts[a]
            z["a_loss_um"] += round(1000 * (exact[a] - lines[a]))
            z["b_loss_um"] += round(1000 * (exact[b] - lines[b]))
            z["before_um"] += round(1000 * before[j])
            z["after_um"] += round(1000 * vals[j])
        data[mode] = {
            **dict(z),
            "added": sum(counts.values()) - sum(schedules["standard"].values()),
            "original": len(old),
            "bad": len(bad),
            "own_bad": len(own),
            "new": len(bad - old),
            "new_own": len(own - issued),
            "invalid": int(bool(issues)),
            "retained": int(not (bad or own or issues)),
        }
    return data


def summarize(rows):
    result = []
    for scope in ("all", "aa", "new_aa"):
        subset = [
            r
            for r in rows
            if scope == "all" or (r["arm"] == "aa" and (scope == "aa" or r["new"]))
        ]
        for k in MODES:
            z = Counter()
            for row in subset:
                z.update(row["scores"][k])
            fields = ["seam_equal", "gather", "ease", "segments_on_failure", "a_loss_um", "b_loss_um", "before_um", "after_um", "added", "original", "bad", "own_bad", "new", "new_own", "invalid", "retained"]
            result.append(
                {
                    "scope": scope,
                    "mode": k,
                    "n": len(subset),
                    **{f: z[f] for f in fields},
                }
            )
    return result


def run(root, paired, refs, full, published):
    dest = root / STUDY
    records = []
    for i, base, restore in parents(root, paired, refs):
        for arm, v in base.items():
            if v is None or prev.flags(v)["mesh"]:
                continue
            records.append(
                {
                    "rank": i,
                    "arm": arm,
                    "new": int(base["hh"] is None),
                    "scores": diagnose(*restore(arm), v["mesh"]),
                }
            )
            if not full:
                break
        if not full and records:
            break
    if len(records) != (4 if full else 1):
        raise ValueError("Failure set changed")
    obj = {
        "parent": RECEIPT,
        "code": digest(Path(__file__)),
        "spec": digest(Path("docs/answer-sampling.md")),
        "rows": records,
    }
    f = dest / ("full.json" if full else "pilot.json")
    if not published:
        dest.mkdir(exist_ok=True)
        if not f.exists():
            record_json(f, obj)
    if (
        compact(read(f)) != compact(obj)
        or read(dest / "pilot.json")["rows"] != records[:1]
    ):
        raise ValueError("Mesh diagnosis drift")
    print(digest(f), flush=True)
    if full:
        table = render(summarize(records))
        if published and table != Path("reports", REPORT).read_bytes():
            raise ValueError("Published table drift")
        print(table.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
