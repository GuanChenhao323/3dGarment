"""Measure fidelity on the designs that switch sewability outcomes and sweep all common floors."""

import argparse
import csv
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_generated_instructions import join
from grade_stitch_addresses import STATUS, replay
from partition_paired_t2 import assemble
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import summarize
from seam_fragments import signature

M = 1_000_000
EXP = M * M
SPEC = Path("docs/paired-fidelity.md")
SEALS = (
    "1302ff82b575c0b79bbea9e5fcf79daf635c3fcb54e09a75bb07cba9d356c6bd",
    "dd93ce05d4bb731802c860f1f2d99e24201ead1b08198b071bb43750bfd6a57a",
    "07b8839f594db228a67134294c4efa49a462f1654b69dae812f6e41ce51385b9",
)
P = "program_emitted"
PAIRS = tuple(
    (P, k)
    for k in (
        "geometry_raw",
        "geometry_equal",
        "geometry_procedure",
        "program_raw",
        "program_equal",
        "program_procedure",
    )
) + (("geometry_procedure", "geometry_equal"),)
PLOT = {"geometry_raw", "geometry_procedure", "program_equal"}
EVENTS = ("gain", "loss", "both", "neither")
POINTS = ("iou_ppm", "f1_ppm")
FIELDS = (
    "generation_rejected",
    "n_gt",
    "n_pred",
    "matched",
    "complete",
    "t2",
    "strict",
    "verified",
    "lost",
    "reassigned",
    *POINTS,
)
GRID = np.arange(0, M + 1, 50000)


def surface(u, v):
    """For every pair of minima count passing rectangles including their upper boundaries."""
    both = u + v
    if any(not 0 <= x <= M or not 0 <= y <= M for x, y in both):
        raise ValueError("Invalid coordinate")
    x = np.unique([0, M, *(a for a, b in both)])
    y = np.unique([0, M, *(b for a, b in both)])
    z = np.zeros((len(x), len(y)), dtype=np.int64)
    for points, sign in ((u, 1), (v, -1)):
        for a, b in points:
            z[np.searchsorted(x, a), np.searchsorted(y, b)] += sign
    z = z[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
    areas = np.diff(x, prepend=0)[:, None] * np.diff(y, prepend=0)[None, :]
    integral = sum(a * b for a, b in u) - sum(a * b for a, b in v)
    if (
        int((areas * z).sum()) != integral
        or z[0, 0] != len(u) - len(v)
        or areas.sum() != EXP
    ):
        raise ValueError("Invalid sweep")
    stats = {
        "positive": int(areas[z > 0].sum()),
        "negative": int(areas[z < 0].sum()),
        "tied": int(areas[z == 0].sum()),
        "minimum": int(z.min()),
        "maximum": int(z.max()),
        "net": int(z[0, 0]),
        "integral": integral,
    }
    sample = z[np.ix_(np.searchsorted(x, GRID), np.searchsorted(y, GRID))]
    return stats, sample


def event(a, b, k):
    return ("neither", "loss", "gain", "both")[2 * a[k] + b[k]]


def differences(seq, k, group):
    counts = dict.fromkeys(
        (
            "neither_down",
            "iou_down",
            "f1_down",
            "both_down",
            "preserved_verified",
            "verified_winners",
            "rejected_loser",
            "preserved_accepted",
            "preserved_verified_accepted",
        ),
        0,
    )
    sums = dict.fromkeys(
        (
            "iou_delta",
            "f1_delta",
            "rejected",
            "rejected_iou",
            "rejected_f1",
            "f1_changed",
            "with_remap",
        ),
        0,
    )
    for a, b in seq:
        if event(a, b, k) != group:
            raise ValueError("Wrong event")
        reject = a["generation_rejected"] or b["generation_rejected"]
        di, df = (a[f] - b[f] for f in POINTS)
        sums["iou_delta"] += di
        sums["f1_delta"] += df
        sums["rejected"] += reject
        sums["rejected_iou"] += reject * di
        sums["rejected_f1"] += reject * df
        sums["f1_changed"] += int(df != 0)
        sums["with_remap"] += int(
            df != 0 and any(t["lost"] or t["reassigned"] for t in (a, b))
        )
        if group in ("gain", "loss"):
            w, l = (a, b) if group == "gain" else (b, a)
            i, f = (int(w[t] < l[t]) for t in POINTS)
            counts[("neither_down", "iou_down", "f1_down", "both_down")[i + 2 * f]] += 1
            counts["verified_winners"] += w["verified"]
            counts["rejected_loser"] += l["generation_rejected"]
            if not i + f:
                counts["preserved_verified"] += w["verified"]
                counts["preserved_accepted"] += 1 - l["generation_rejected"]
                counts["preserved_verified_accepted"] += w["verified"] * (
                    1 - l["generation_rejected"]
                )
    return {"event": group, "n": len(seq), **counts, **sums}


def panels(row, k):
    return tuple(row[f] for f in POINTS) if row[k] else None


def qualify(seq, k):
    points = [[panels(r[j], k) for r in seq] for j in (0, 1)]
    stats, grid = surface(*[[p for p in a if p is not None] for a in points])
    delta = np.array(
        [[(p[0] * p[1] if p else 0) for p in a] for a in points], dtype=np.int64
    )
    net = delta[0] - delta[1]
    if stats["integral"] != int(net.sum()):
        raise ValueError("Unpaired integral")
    rng = np.random.default_rng(1212)
    draws = np.concatenate(
        [
            net[rng.integers(0, len(net), size=(500, len(net)))].mean(1)
            for _ in range(20)
        ]
    )
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        **stats,
        "mean_ppm": round(float(net.mean()) / M),
        "lo_ppm": round(float(lo) / M),
        "hi_ppm": round(float(hi) / M),
    }, grid


def tables(rows):
    switches = []
    surfaces = []
    samples = []
    for left, right in PAIRS:
        seq = [(r["scores"][left], r["scores"][right]) for r in rows]
        for k in ("t2", "verified"):
            meta = {"method": left, "control": right, "metric": k}
            stats, grid = qualify(seq, k)
            group = [
                differences([(a, b) for a, b in seq if event(a, b, k) == e], k, e)
                for e in EVENTS
            ]
            if (
                sum(s["n"] for s in group) != 500
                or group[0]["n"] - group[1]["n"] != stats["net"]
            ):
                raise ValueError("Incomplete comparison")
            for name, f in zip(("iou_delta", "f1_delta"), POINTS, strict=True):
                if sum(s[name] for s in group) != sum(a[f] - b[f] for a, b in seq):
                    raise ValueError("Wrong fidelity decomposition")
            switches.extend({**meta, **s} for s in group)
            surfaces.append({**meta, "n": len(seq), **stats})
            if left == P and right in PLOT:
                for x, line in zip(GRID, grid, strict=True):
                    samples.append(
                        {
                            **meta,
                            "iou": int(x),
                            **{
                                f"f{y}": int(n) for y, n in zip(GRID, line, strict=True)
                            },
                        }
                    )
    return {
        "paired_fidelity_events.csv": switches,
        "paired_fidelity_area.csv": surfaces,
        "paired_fidelity_grid.csv": samples,
    }


def baseline(validation):
    grade = validation / "grade"
    manifest = read(validation / "inputs.json")
    proof = read(validation / "graded.json")
    if not (
        manifest["split"] == "val"
        and len(manifest["cases"]) == proof["n"] == 500
        and proof["scores"] == digest(grade / "scores.csv")
        and proof["protocol"] == digest(grade / "protocol.json")
    ):
        raise ValueError("Development only")
    with (grade / "scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, value in r.items():
            if k not in ("arm", "method", "status"):
                r[k] = (
                    None
                    if not value
                    else float(value)
                    if k in ("iou", "f1", "cd_mm", "max_l1_mm")
                    else int(value)
                )
    if summarize(rows, 500) != read(grade / "summary.json"):
        raise ValueError("Drift in baseline")
    return assemble(rows, 500)


def validate(r):
    if (
        sum(r[k] for k in STATUS) != 1
        or not 0 <= r["verified"] <= r["strict"] <= r["t2"] <= 1
        or r["strict"] != r["t2"] * r["complete"]
        or r["verified"]
        and r["f1_ppm"] != M
        or any(not 0 <= r[k] <= M for k in POINTS)
        or r["generation_rejected"]
        and any(r[k] for k in (*POINTS, "t2"))
        or r["relation_rejected"]
        or r["solver_failed"]
    ):
        raise ValueError("Inconsistent stored result")
    return {k: r[k] for k in FIELDS}


def combine(primary, lookup, cont):
    output = {}
    for arm in ("geometry", "program"):
        prefix = arm + "_"
        archive = cont["arms"][arm]["scores"]
        for method in ("raw", "equal", "predicted", "declared"):
            if arm == "geometry" and method == "predicted":
                continue
            name = prefix + method
            old = primary[name]
            v = archive[method]
            if (
                not v[old["status"]]
                or any(
                    v[t] != old[t]
                    for t in ("t2", "strict", "complete", "matched", "n_gt", "n_pred")
                )
                or any(v[t + "_ppm"] != round(old[t] * M) for t in ("iou", "f1"))
            ):
                raise ValueError("Continuation mismatch")
            if method == "declared":
                continue
            if method != "raw":
                key = P if method == "predicted" else name
                r = lookup["results"][key]
                replay(r, old)
                if validate(r) != validate(v):
                    raise ValueError("Second archive disagrees")
                name = key
            output[name] = validate(v)
        key = prefix + "procedure"
        output[key] = validate(lookup["results"][key])
        for k in ("n_pred", "n_gt", "matched", "generation_rejected", "complete"):
            if (
                len({r[k] for code, r in output.items() if code.startswith(prefix)})
                != 1
            ):
                raise ValueError("Drawing changed")
    return output


def run(validation, lookup, continuation, root, first, published):
    private(root)
    seals = [
        digest(p)
        for p in (
            validation / "graded.json",
            lookup / "all/done.json",
            continuation / "all.json",
        )
    ]
    if tuple(seals) != SEALS:
        raise ValueError("Changed archives")
    a, files = inputs(lookup, "all", "grade_stitch_addresses")
    b, idx = join(continuation)
    if not (
        a["refs"] == read(validation / "grade/protocol.json")["reference"]
        and b["scores"] == digest(validation / "grade/scores.csv")
        and b["base"] == digest(validation / "grade/protocol.json")
    ):
        raise ValueError("Different reference")
    orig = baseline(validation)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(
                (
                    "partition_paired_t2",
                    "grade_stitch_addresses",
                    "exchange_generated_instructions",
                    "score_stitch_program",
                    "direct_gather_mode",
                    "compare_vertex_transfer",
                )
            ),
        },
        "seals": seals,
    }
    dest = root / "paired_fidelity"
    if published:
        prev, ff = inputs(dest, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Stale grade")
    elif not first:
        prev, ff = inputs(dest, "first", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Pilot changed")
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        c = read(continuation / name)
        if not (
            c["rank"] == i
            and digest(continuation / name) == idx[name]
            and c["protocol"] == digest(continuation / "protocol.json")
        ):
            raise ValueError("Stale continuation")
        s = combine(orig[i - 1], checked(lookup, files, i), c)
        r = {"rank": i, "scores": s, "input": [files[name], idx[name]]}
        if (
            not first
            and (published or i <= 8)
            and checked(dest, ff, i) != {**r, "source": digest(dest / "protocol.json")}
        ):
            raise ValueError("Changed pairing")
        rows.append(r)
    data = {} if first else tables(rows)
    if published:
        for k, t in data.items():
            if (
                not render(t)
                == (dest / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Stale table")
        print("Verified paired outcomes and threshold areas")
        return
    dest.mkdir(exist_ok=True)
    record_json(dest / "protocol.json", stamp)
    saved = {}
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(dest / name, {**r, "source": digest(dest / "protocol.json")})
        saved[name] = digest(dest / name)
    finish(dest, "first" if first else "all", saved, data)
    for k in data:
        print(k, digest(dest / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "lookup", "continuation", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
