"""Does the generated instruction recover the reference request at the same address?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

MODELS = (
    "equal",
    "threshold",
    "measured",
    "coupled",
    "backoff",
    "local",
    "separate_fixed",
    "separate",
)
PAIRS = (
    ("coupled", "measured"),
    ("separate", "backoff"),
    ("separate", "local"),
    ("separate", "separate_fixed"),
    ("separate", "equal"),
)
KINDS = ("seam_equal", "ease", "gather", "other_gather")
STEPS = ("target", "pred", "match", "kind", "side", "exact", "one", "three", "longer")
SCRIPT_NAMES = (
    "grade_panel_vectors",
    "draw_signed_feed",
    "grade_signed_feed",
    "draw_structural_closure",
    "grade_structural_closure",
    "grade_geometry_controls",
    "draw_geometry_controls",
)


def expected(gt, graph):
    result = {}
    for stitch in gt.stitches:
        a, b = stitch.a, stitch.b
        c = graph.seam_relation_for_stitch(a, b)
        if not c or c.type not in KINDS[:3]:
            raise ValueError("Unknown independent relation")
        x = c.args
        key = pair(a, b)
        if key in result or pair(x["a"], x["b"]) != key:
            raise ValueError("Invalid reference address")
        kind = c.type
        value = (
            x.get("r")
            if kind == "gather"
            else x.get("r_max")
            if kind == "ease"
            else None
        )
        result[key] = (kind, tuple(x["a"]), value, gt.edge(tuple(x["b"])).length())
    return result


def groups(kind, value):
    yield "all"
    yield kind
    if kind == "gather" and abs(value - 1.1) > 1e-6:
        yield "other_gather"


def agreement(kind, value, length, op, direction):
    if op is None or op[0] != kind:
        return {}
    if kind == "seam_equal":
        return dict.fromkeys(STEPS[3:], 1)
    if tuple(op[1]) != direction:
        return {"kind": 1}
    # Reapply the predicted request to the target receiver. For ease compare
    # the upper boundary of the two allowable intervals, not a required length.
    scale = 0 if kind == "gather" else 1
    error = abs(op[3] - value) * length / (scale + value)
    return {
        "kind": 1,
        "side": 1,
        "exact": int(abs(op[3] - value) < 1e-6),
        "one": int(error <= 1),
        "three": int(error <= 3),
        "longer": int(1.2 * error <= 3),
    }


def score(truth, stitches, operations, trace):
    counts = {k: Counter() for k in ("all", *KINDS)}
    for kind, _, v, _ in truth.values():
        for k in groups(kind, v):
            counts[k]["target"] += 1
    ops = {pair(*op[1:3]): op for op in operations}
    if len(ops) != len(operations):
        raise ValueError("Duplicate predictions")
    seen = set()
    for i, (s, link) in enumerate(zip(stitches, trace, strict=True)):
        a, b = s[:2]
        op = ops.pop(pair(a, b), None)
        if op:
            for k in groups(op[0], op[3] if len(op) > 3 else None):
                counts[k]["pred"] += 1
        if link["stitch"] != i:
            raise ValueError("Address order changed")
        if link["source"] == "unmatched":
            continue
        if link["source"] != "gt_match":
            raise ValueError("Predicted label used for grading")
        ga, gb = link["gt"]
        key = pair(ga, gb)
        if key in seen:
            raise ValueError("Repeated reference match")
        seen.add(key)
        kind, donor, value, length = truth[key]
        if kind != link["type"]:
            raise ValueError("Reference type changed")
        direction = tuple(a if tuple(ga) == donor else b)
        hits = agreement(kind, value, length, op, direction)
        for k in groups(kind, value):
            counts[k]["match"] += 1
            counts[k].update(hits)
    if ops:
        raise ValueError("Instruction for absent stitch")
    all_ = counts["all"]
    full = bool(truth) and len(seen) == len(truth) == len(stitches)
    all_["complete"] = int(full)
    all_["full_rule"] = int(full and all_["three"] == len(truth))
    all_["full_side"] = int(full and all_["side"] == len(truth))
    all_["full_exact"] = int(full and all_["exact"] == len(truth))
    all_["full_gathers"] = int(
        full
        and counts["gather"]["target"] > 0
        and counts["gather"]["target"]
        == counts["gather"]["three"]
        == counts["gather"]["pred"]
    )
    return counts


def materialize(b, s, g, d, r, c, z):
    # Resolve the archived deduplication maps independently for each stage.
    block = s["paths"]["plain"]
    entries = block["entries"].copy()
    traces = {"prior": b["proof"]["late"]["initial"]}
    for m, owner in block["owners"].items():
        entries[m] = entries[owner]
        if owner != "prior":
            traces[m] = g["proof"]["plain"][owner]["initial"]
        else:
            traces[m] = traces["prior"]
    traces["post"] = b["proof"]["free"]["initial"]
    for src, grade in ((z, c), (d, r)):
        entries.update(src["entries"])
        for m, owner in src["owners"].items():
            entries[m] = entries[owner]
            t = grade["proof"][m]
            traces[m] = traces[t["owner"]] if "owner" in t else t["initial"]
    return entries, traces


def one(truth, records):
    _b, _s, _g, _d, r, c, _z = records
    stats = {**c["scores"], **r["scores"]}
    valid = stats["separate"]["valid"]
    if valid:
        entries, traces = materialize(*records)
        stitches = entries["prior"]["drawing"]["geometry"]["stitches"]
    results = {}
    for m in MODELS:
        ev = stats[m]
        if bool(ev["valid"]) != bool(valid):
            raise ValueError("Mixed generation status")
        if valid:
            obj = entries[m]["drawing"]["geometry"]
            if obj["stitches"] != stitches:
                raise ValueError("Different predicted stitch order")
            ops = expand(obj, entries[m]["rules"])
        for mode in ("pinned", "own"):
            link = (
                traces["prior" if mode == "pinned" else m]["correspondence"]
                if valid
                else []
            )
            scored = score(truth, stitches if valid else [], ops if valid else [], link)
            x = scored["all"]
            if x["match"] != ev["pinned" if mode == "pinned" else "matched"]:
                raise ValueError("Map changed")
            if mode == "own":
                if x["complete"] != ev["complete"]:
                    raise ValueError("Incomplete denominator")
                x.update(
                    verified=ev["verified"],
                    verified_rule=ev["verified"] * x["full_rule"],
                    exact_verified_rule=ev["exact_verified"] * x["full_rule"],
                    t2=ev["t2"],
                    t2_rule=ev["t2"] * x["full_rule"],
                )
            if mode == "pinned" and (
                scored["gather"]["side"] != ev["donor"]
                or scored["other_gather"]["target"] < ev["nonmodal"]
                or scored["other_gather"]["match"] != ev["nonmodal"]
            ):
                raise ValueError("Disagreement with archived donor count")
            results.setdefault(mode, {})[m] = scored
    return results


def table(rows):
    data = []
    comparisons = []
    for tag, part in [("total", rows), ("unseen", [r for r in rows if r["unseen"]])]:
        if not part:
            continue
        for mode in ("pinned", "own"):
            for kind in ("all", *KINDS):
                fields = STEPS + (
                    "complete",
                    "full_rule",
                    "full_side",
                    "full_exact",
                    "full_gathers",
                    "verified",
                    "verified_rule",
                    "exact_verified_rule",
                    "t2",
                    "t2_rule",
                )
                for m in MODELS:
                    v = Counter()
                    for r in part:
                        v.update(r["scores"][mode][m][kind])
                    data.append(
                        {
                            "support": tag,
                            "map": mode,
                            "method": m,
                            "subset": kind,
                            "n": len(part),
                            **{
                                f: v[f]
                                if (
                                    f in STEPS
                                    or (
                                        kind == "all"
                                        and (
                                            mode == "own"
                                            or f.startswith("full")
                                            or f == "complete"
                                        )
                                    )
                                )
                                else ""
                                for f in fields
                            },
                        }
                    )
                if kind not in ("gather", "all", "other_gather"):
                    continue
                for a, b in PAIRS:
                    keys = ("side", "three", "longer")
                    if mode == "own" and kind == "all":
                        keys += ("full_rule", "verified_rule")
                    delta = np.array(
                        [
                            [
                                r["scores"][mode][a][kind].get(k, 0)
                                - r["scores"][mode][b][kind].get(k, 0)
                                for k in keys
                            ]
                            for r in part
                        ]
                    )
                    for k, vec, bounds in zip(
                        keys, delta.T, interval(delta), strict=True
                    ):
                        comparisons.append(
                            {
                                "support": tag,
                                "map": mode,
                                "subset": kind,
                                "left": a,
                                "right": b,
                                "metric": k,
                                "n": len(part),
                                "gain": int((vec > 0).sum()),
                                "loss": int((vec < 0).sum()),
                                "delta": int(vec.sum()),
                                "mean_ppm": bounds[0],
                                "lo_ppm": bounds[1],
                                "hi_ppm": bounds[2],
                            }
                        )
    return {"recovery.csv": data, "differences.csv": comparisons}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, SCRIPT_NAMES, strict=True)),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[4]["refs"] != digest(refs)
        or meta[4]["inputs"][-1] != digest(roots[3] / "protocol.json")
    ):
        raise ValueError("Wrong paired inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *SCRIPT_NAMES,
                    "score_coupled_images",
                    "summarize_visual_mates",
                    "score_stitch_program",
                )
            ),
            "refs": digest(refs),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    pilot = None
    if not first:
        _, pilot = inputs(out, "first", "score_rule_recovery")
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        hashes = [h[name] for h in locks]
        data = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        if (
            data[4]["input"] != [hashes[k] for k in [0, 1, 2, 5, 3]]
            or data[5]["input"][0] != hashes[6]
        ):
            raise ValueError("Mixed archive cases")
        truth = expected(*reference(ref))
        result = one(truth, data)
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            "unseen": data[4]["unseen"],
            "scores": result,
        }
        record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        if i <= 8 and pilot is not None and files[name] != pilot[name]:
            raise ValueError("First batch changed")
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, table(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(SCRIPT_NAMES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
