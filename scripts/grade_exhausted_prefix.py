"""Evaluate recovered stitch lists after the original paired grade has been sealed."""

import argparse
import csv
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from predict_stitch_program import batches, digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import assess, parse_output, reference
from seam_fragments import signature
from seam_reach import bound, locked
from shared_endpoint_bound import diagnose

from sewable.gen.stitch_program import ARMS, compact

POLICIES = ("original", "capacity", "vote")


def can_stop(matches, n):
    if not n or len(matches) < n:
        return 0
    return int(all(x["source"] == "gt_match" for x in matches[:n]))


def exact(raw, recorded):
    return {k: str(v) if v is not None else "" for k, v in raw.items()} == recorded


def metrics(raw, other, trace, text, arm):
    valid = raw["status"] in ("ok", "no_match")
    links = trace.get("reference_map", [])
    potential = can_stop(links, raw["n_gt"])
    if (
        len(links) != raw["n_pred"]
        or raw["complete"] > potential
        or sum(x["source"] == "gt_match" for x in links) != raw["matched"]
    ):
        raise ValueError("Invalid correspondence")
    status = "incomplete"
    evidence = {}
    if raw["complete"]:
        oracle = trace["arms"]["declared"]["operations"]
        p = parse_output(text, arm)[0]
        pins = locked(p)
        bounds = [float(bound(p, t, pins)) for t in oracle]
        if max(bounds) > 3.00001:
            evidence = {"status": "single", "bounds": bounds}
        else:
            evidence = diagnose(p, oracle)
        status = evidence["status"]
    v = {
        k: raw[k]
        for k in (
            "n_gt",
            "n_pred",
            "matched",
            "unmatched",
            "missing",
            "complete",
            "t2",
            "strict",
            "t1_fail",
        )
    }
    v.update(
        valid=int(valid),
        rejected=int(not valid),
        no_match=int(raw["status"] == "no_match"),
        count=int(raw["n_gt"] == raw["n_pred"]),
        can_stop=potential,
        iou_ppm=round(raw["iou"] * 1e6),
        f1_ppm=round(raw["f1"] * 1e6),
        blocked=int(status in ("single", "joint")),
        witness=int(status in ("initial", "witness")),
        unknown=int(status == "unknown"),
    )
    for m in ("equal", "declared"):
        v.update({m + "_" + k: other[m][k] for k in ("strict", "t2", "solver_failed")})
    if v["blocked"] + v["unknown"] + v["witness"] != v["complete"]:
        raise ValueError("Reach classification")
    return v, evidence


def one(i, arm, text, info, truth, baseline):
    stats = {}
    proof = {}
    cache = {}
    for m in POLICIES:
        proposal = info.get(m, text)
        a = arm if proposal == text else "geometry"
        if proposal not in cache:
            rows, tr = assess(i, a, proposal, *truth)
            if m == "original" and any(
                not exact(r, baseline[i, arm, r["method"]]) for r in rows
            ):
                raise ValueError("Changed primary grade")
            group = {r["method"]: r for r in rows}
            v, evidence = metrics(group["raw"], group, tr, proposal, a)
            cache[proposal] = v
            proof[m] = {"reach": evidence, "mapping": tr.get("reference_map", [])}
        stats[m] = cache[proposal]
    a = stats["original"]
    if ("capacity" in info and (text or not info["exhausted"])) or a["valid"] > info[
        "complete"
    ]:
        raise ValueError("Intervened on an accepted sample")
    if "capacity" in info:
        x, y = stats["capacity"], stats["vote"]
        if (
            x["valid"]
            and y["valid"]
            and (x["iou_ppm"] != y["iou_ppm"] or y["can_stop"] > x["can_stop"])
        ):
            raise ValueError("Inconsistent prefix comparison")
    h = info["header"]
    flags = {
        "exhausted": info["exhausted"],
        "dead": info["dead"],
        "finished": info["complete"],
        "limited": 1 - info["dead"] - info["complete"],
        "header_missing": int(h is None),
        "header_correct": int(h == a["n_gt"]),
        "header_low": int(h is not None and h < a["n_gt"]),
        "header_high": int(h is not None and h > a["n_gt"]),
        "panel_correct": int(info["panels"] == len(truth[0].panels)),
        "shortened": int("capacity" in info and info["capacity"] != info["vote"]),
    }
    return {"scores": stats, "flags": flags, "proof": proof}


def report(rows):
    scores = []
    pairs = []
    for arm in ARMS:
        for tag in ("all", "exhausted", "other"):
            group = [
                r[arm]
                for r in rows
                if tag == "all"
                or (tag == "exhausted") == bool(r[arm]["flags"]["exhausted"])
            ]
            if not group:
                continue
            n = len(group)
            labels = {"support": tag, "arm": arm, "n": n}
            flags = {k: sum(r["flags"][k] for r in group) for k in group[0]["flags"]}
            for m in POLICIES:
                views = [r["scores"][m] for r in group]
                total = {k: sum(v[k] for v in views) for k in views[0]}
                for k in ("iou_ppm", "f1_ppm"):
                    total[k] = round(total[k] / n)
                scores.append({**labels, "method": m, **flags, **total})
            for a, b in (
                ("capacity", "original"),
                ("vote", "original"),
                ("vote", "capacity"),
            ):
                for k in (
                    "valid",
                    "complete",
                    "t2",
                    "strict",
                    "count",
                    "f1_ppm",
                    "matched",
                    "can_stop",
                    "equal_strict",
                ):
                    d = [r["scores"][a][k] - r["scores"][b][k] for r in group]
                    pairs.append(
                        dict(
                            **labels,
                            method=a,
                            control=b,
                            metric=k,
                            increase=sum(x > 0 for x in d),
                            decrease=sum(x < 0 for x in d),
                            total=sum(d),
                        )
                    )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(study, pred, draw, refs, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    root = pred / "first" if first else pred
    seal = read(root / "graded.json")
    grade = root / "grade"
    p = read(grade / "protocol.json")
    cfg, files = inputs(draw, part, "close_exhausted_prefix")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cfg["inputs"] == digest(pred / "plan.json")
        and seal["n"] == n
        and seal["protocol"] == digest(grade / "protocol.json")
        and seal["scores"] == digest(grade / "scores.csv")
        and p["reference"] == digest(refs)
        and p["score"] == digest(Path(__file__).with_name("score_stitch_program.py"))
        and p["solver"] == digest(Path(__file__).with_name("solve_local_seam_graph.py"))
        and p["transfer"] == digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Changed primary study")
    with (grade / "scores.csv").open(newline="") as src:
        raw = list(csv.DictReader(src))
    baseline = {(int(v["rank"]), v["arm"], v["method"]): v for v in raw}
    if len(raw) != len(baseline) or len(raw) != n * 7:
        raise ValueError("Missing primary scores")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "draw": digest(draw / "protocol.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "close_exhausted_prefix",
                    "score_stitch_program",
                    "score_coupled_images",
                    "seam_reach",
                    "shared_endpoint_bound",
                    "solve_local_seam_graph",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    prev = None if first else inputs(out, "first", "grade_exhausted_prefix")[1]
    if prev:
        from decode_paired_development import require_first

        require_first(pred)
    cases = read(root / "inputs.json")["cases"]
    records = cohort(study / "paired", refs)[:n]
    if not len(records) == len(cases) == n or any(
        r["garment_id"] != c["garment_id"] for r, c in zip(records, cases, strict=True)
    ):
        raise ValueError("Wrong validation order")
    output = {}
    rows = []
    for j, group in enumerate(batches(cases, 8)):
        start = group[0]["rank"]
        key = f"batch_{start:04d}.json"
        data = {}
        for a in ARMS:
            name = a + "_" + key
            h = digest(root / a / key)
            if files[name] != digest(draw / name):
                raise ValueError("Different candidates")
            item = read(draw / name)
            if not (
                h == seal["batches"][a][j] == item["input"]
                and item["source"] == digest(draw / "protocol.json")
                and item["arm"] == a
                and item["rank"] == start
            ):
                raise ValueError("Changed emitted stream")
            data[a] = list(
                zip(read(root / a / key)["texts"], item["items"], strict=True)
            )
        for l, c in enumerate(group):
            i = c["rank"]
            dest = f"case_{i:03d}.json"
            if prev and i <= 8:
                if digest(out / dest) != prev[dest]:
                    raise ValueError("First evidence changed")
                row = read(out / dest)
                if row["source"] != stamp or row["rank"] != i:
                    raise ValueError("Stale case")
            else:
                truth = reference(records[i - 1])
                row = {
                    "rank": i,
                    "source": stamp,
                    **{a: one(i, a, *data[a][l], truth, baseline) for a in ARMS},
                }
                record_json(out / dest, json.loads(compact(row)))
            output[dest] = digest(out / dest)
            rows.append(row)
        print(len(rows), flush=True)
    finish(out, part, output, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "pred", "draw", "refs", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
