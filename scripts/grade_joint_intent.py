"""Paired end-to-end grading on both predicted graphs using crossed relation heads."""

import argparse
import json
from pathlib import Path

import numpy as np
from couple_image_drawings import ARMS, inputs
from evaluate_joint_drawings import EFFECTS, KEYS, compute
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import ARMS as SOURCES
from sewable.gen.stitch_program import compact

METHODS = [
    "raw",
    *[mode + "_" + m for mode in ("independent", "coupled") for m in ARMS],
]
COLUMNS = KEYS + ["failed"]
SCRIPTS = (
    "fit_joint_intent",
    "infer_joint_intent",
    "evaluate_joint_drawings",
    "couple_image_drawings",
    "generate_coupled_panels",
    "score_incidence_rules",
    "score_coupled_images",
    "rematch_coupled_images",
    "coupled_drawing",
    "solve_local_seam_graph",
    "summarize_coupled_images",
    "summarize_visual_mates",
)


def extract(audit):
    if audit["outcome"] != "evaluated":
        return {m: {**dict.fromkeys(KEYS, 0), "failed": 1} for m in METHODS}
    base = {r["method"]: r for r in audit["base"]["rows"]}
    matches = {r["method"]: r for r in audit["shape"] if r["mode"] == "independent"}
    result = {}
    for m in ["raw", *ARMS]:
        r = base[m]
        valid = int(r["status"] in ("ok", "no_match"))
        item = {k: int(r.get(k, 0)) for k in KEYS}
        item.update(
            valid=valid, failed=1 - valid, no_match=int(r["status"] == "no_match")
        )
        if m == "raw":
            if not valid or r["motion"] != 0:
                raise ValueError("Raw geometry changed")
            item.update(
                post_complete=r["complete"],
                post_directed=r["directed"],
                stable_cut=r["directed"] * (1 - r["t1_fail"]),
                iou_ppm=round(r["iou"] * 1e6),
                f1_ppm=round(r["f1"] * 1e6),
                cd_um=round(r["cd_mm"] * 1000),
            )
            result["raw"] = item
        else:
            if matches[m]["valid"] != valid:
                raise ValueError("Changed outcome")
            item.update({k: matches[m][k] for k in KEYS if k in matches[m]})
            result["independent_" + m] = item
            coupled = audit["scores"][m]
            result["coupled_" + m] = {**coupled, "failed": 1 - coupled["valid"]}
    return result


def summarize(data):
    summary = []
    effects = []
    if [r["rank"] for r in data] != list(range(1, len(data) + 1)):
        raise ValueError("Duplicated or reordered designs")
    for support in ("total", "seen", "unseen"):
        group = [
            r
            for r in data
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        if not group:
            continue
        n = len(group)
        for source in SOURCES:
            for method in METHODS:
                vals = [x[source][method] for x in group]
                if any(
                    r["valid"] + r["failed"] != 1
                    or max(r["t2"], r["stable_cut"]) > r["valid"]
                    for r in vals
                ):
                    raise ValueError("Failed design scored as valid")
                counts = {k: sum(r[k] for r in vals) for k in COLUMNS}
                for k in ("iou_ppm", "f1_ppm"):
                    counts[k] = round(counts[k] / n)
                counts["cd_um"] = (
                    round(counts["cd_um"] / counts["valid"]) if counts["valid"] else ""
                )
                summary.append(
                    {
                        "support": support,
                        "source": source,
                        "method": method,
                        "n": n,
                        **counts,
                    }
                )
        pairs = [("program", "raw", "geometry", "raw")]
        for mode in ("independent", "coupled"):
            program = mode + "_visual_program"
            geometry = mode + "_visual_geometry"
            equal = mode + "_equal"
            pairs.extend(
                [("program", program, "geometry", m) for m in ("raw", equal, geometry)]
            )
            for src in SOURCES:
                pairs.extend((src, program, src, m) for m in (equal, geometry))
        for a, m, b, k in pairs:
            delta = np.array(
                [
                    [
                        (x[a][m][v] - x[b][k][v]) / (1e6 if v.endswith("_ppm") else 1)
                        for v in EFFECTS
                    ]
                    for x in group
                ]
            )
            for key, col, (avg, lo, hi) in zip(
                EFFECTS, delta.T, interval(delta), strict=True
            ):
                effects.append(
                    {
                        "support": support,
                        "source": a,
                        "method": m,
                        "control": b,
                        "baseline": k,
                        "metric": key,
                        "n": n,
                        "higher": int((col > 0).sum()),
                        "lower": int((col < 0).sum()),
                        "tied": int((col == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return summary, effects


def run(paired, refs, features, study, out, pilot):
    tables = {}
    groups = {}
    proofs = {}
    inventory = None
    for arm in SOURCES:
        fit = study / arm
        d = fit / "reranked"
        cfg = read(fit / "protocol.json")
        meta = read(d / "rules/protocol.json")
        shape = read(d / "structure/protocol.json")
        if (
            cfg["arm"] != arm
            or cfg["joint"] != digest(study / "protocol.json")
            or meta["source_arm"] != arm
            or meta["joint"] != cfg["joint"]
            or meta["weights"]
            != {a: digest(study / a / "protocol.json") for a in SOURCES}
            or meta["code"] != digest(Path(__file__).with_name("infer_joint_intent.py"))
            or shape["plans"] != digest(d / "graphs/protocol.json")
            or shape["rows"] != digest(d / "structure/rows.csv")
        ):
            raise ValueError("Inconsistent graph or supervision")
        premise = (cfg["paired"], cfg["blocks"], cfg["pilot"])
        if inventory is None:
            inventory = inputs(
                paired, features, fit, d / "graphs", d / "draw", d / "rules"
            )
            common = premise
        elif (
            premise != common
            or any(
                (
                    read(d / f"{sub}/protocol.json")[key]
                    != digest(d / f"{sub}/{name}.json")
                )
                for sub, key, name in (
                    ("graphs", "graphs", "graphs"),
                    ("draw", "predictions", "predictions"),
                    ("rules", "rules", "rules"),
                )
            )
            or (
                read(d / "graphs/protocol.json")["fit"] != digest(fit / "protocol.json")
                or read(d / "draw/protocol.json")["graphs"] != shape["plans"]
                or read(d / "draw/protocol.json")["method"] != "joint"
                or meta["drawing"] != digest(d / "draw/protocol.json")
            )
        ):
            raise ValueError("Different drawing conditions")
        proofs[arm] = [
            digest(d / sub / "protocol.json")
            for sub in ("graphs", "draw", "rules", "structure")
        ]
        tables[arm] = list(
            zip(
                read(d / "draw/predictions.json"),
                read(d / "rules/rules.json"),
                strict=True,
            )
        )
        groups[arm] = [
            (int(r["rank"]), int(r["unseen"]))
            for r in rows(d / "structure/rows.csv")
            if r["method"] == "joint"
        ]
        if len(tables[arm]) != 500 or len(groups[arm]) != 500:
            raise ValueError("Missing design")
    if (
        groups["geometry"] != groups["program"]
        or sum(u for _, u in groups["geometry"]) != 111
    ):
        raise ValueError("Changed split")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "inputs": proofs,
            "refs": digest(refs),
            "code": digest(Path(__file__)),
            "sources": {
                k: digest(Path(__file__).with_name(k + ".py")) for k in SCRIPTS
            },
        },
    )
    data = []
    for i in range(1, 9 if pilot else 501):
        rank, unseen = groups["geometry"][i - 1]
        path = out / f"case_{i:03d}.json"
        if rank != i:
            raise ValueError("Rank mismatch")
        if not path.exists():
            results = {}
            details = {}
            for arm in SOURCES:
                raw, prop = tables[arm][i - 1]
                if arm == "program" and (raw, prop) == tables["geometry"][i - 1]:
                    details[arm] = {"outcome": "shared"}
                    results[arm] = results["geometry"]
                else:
                    audit = compute(i, raw, prop, inventory, cases[i - 1])
                    results[arm] = extract(audit)
                    details[arm] = audit
            record_json(
                path,
                json.loads(
                    compact({"rank": i, "unseen": unseen, **results, "audit": details})
                ),
            )
        item = read(path)
        if item["rank"] != i or item["unseen"] != unseen:
            raise ValueError("Wrong checkpoint")
        item.pop("audit")
        data.append(item)
        if i % 10 == 0:
            print(i, flush=True)
    summary, effects = summarize(data)
    folder = out / ("pilot" if pilot else "full")
    folder.mkdir(exist_ok=False)
    write(folder / "summary.csv", summary)
    write(folder / "contrasts.csv", effects)
    print("complete", len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "features", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
