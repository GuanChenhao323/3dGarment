"""Score official AIpparel edits against untouched published targets and input-copy controls."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import duckdb
import numpy as np
from adaptive_sleeve_handoff import arcs
from bound_pattern_contour_distance import samples
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist
from test_external_sleeve_length_handoffs import NAMES, measurements
from test_paired_release_grading import comparable, score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def register(a):
    reg = read(a.roster / "registration.json")
    paths = {
        c["gid"].split("__")[-1]: (h, n, c)
        for h, rs in (("plain", reg["published_plain"]), ("gather", reg["cases"]))
        for n, c in enumerate(rs, 1)
    }
    if len(paths) != 24:
        raise ValueError("Expected the registered 24 official test sources")
    with duckdb.connect(config={"threads": 1}) as con:
        results = con.execute(
            "SELECT idx, edit_instruction, edited_pattern FROM read_parquet(?) WHERE idx IN (SELECT unnest(?))",
            [str(a.snapshot / "gcd-mm.parquet"), list(paths)],
        ).fetchall()
    targets = []
    if len(results) != len(paths) or {r[0] for r in results} != set(paths):
        raise ValueError("Mismatched target records")
    for sid, text, goal in results:
        if not goal or text != "Make the sleeves longer.":
            raise ValueError("Missing or changed edit")
        h, n, c = paths[sid]
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        raw = folder / (sid + "_specification.json")
        assert digest(raw) == c["spec"]
        target = a.targets / f"{h}{n}.json"
        record_json(
            target, {"pattern": json.loads(goal), "properties": read(raw)["properties"]}
        )
        targets.append({"history": h, "rank": n, "target": digest(target)})
    record_json(
        a.targets / "registered.json",
        {"registry": digest(a.roster / "registration.json"), "targets": targets},
    )


def diameter(panel):
    # Every true boundary point is within radius of a sampled boundary point.
    pts = np.vstack([samples(e, 0.25)[0] for e in panel.edges])
    if len(pts) < 2:
        raise ValueError("Empty boundary")
    try:
        hull = pts[ConvexHull(pts).vertices]
    except QhullError:
        hull = np.unique(pts, axis=0)
    lo = float(pdist(hull).max()) if len(hull) >= 2 else 0.0
    return lo, lo + 0.5


def reorigin(doc):
    out = deepcopy(doc)
    if out["properties"]["curvature_coords"] != "relative":
        raise ValueError("Expected relative curve coordinates")
    for panel in out["pattern"]["panels"].values():
        vertices = np.asarray(panel["vertices"], float)
        panel["vertices"] = (vertices - vertices[0]).tolist()
    return out


def observables(pat, arm):
    recoverable = (KeyError, ValueError, IndexError, ZeroDivisionError)
    try:
        edge = arcs(pat)
        ratio = (
            sum(s for s, t in edge) / sum(t for s, t in edge)
            if len(edge) == 4
            else None
        )
    except recoverable:
        ratio = None
    try:
        m = measurements(pat, arm)
        length = m["right_sleeve_f"][0] if m else None
    except recoverable:
        length = None
    return ratio, length


def assess(doc, target, arm):
    expected = load_garmentcode(target)
    p = load_garmentcode(doc)
    both = set(p.panels) & set(expected.panels)
    lower = {}
    for name in sorted(both):
        low, high = diameter(p.panels[name])
        reflo, refhi = diameter(expected.panels[name])
        # Hausdorff distance >= half the diameter discrepancy, even after isometries.
        lower[name] = max(0, low - refhi, reflo - high) / 2
    all_named = set(NAMES) <= both
    compatible = comparable(p, expected)
    strict = (
        score(reorigin(doc), load_garmentcode(reorigin(target)))["full"]
        if compatible
        else 0
    )
    ratio, reach = observables(p, arm)
    refq, refreach = observables(expected, arm)
    return {
        "status": "scored",
        "panels": len(p.panels),
        "target_panels": len(expected.panels),
        "missing_panels": len(set(expected.panels) - both),
        "extra_panels": len(set(p.panels) - both),
        "four_sleeves": int(all_named),
        "stitches": len(p.stitches),
        "target_stitches": len(expected.stitches),
        "topology": int(compatible),
        "reorigin_full": strict,
        "max_diameter_lower_mm": max(lower.values(), default=None),
        "sleeve_diameter_lower_mm": max(
            (lower[k] for k in NAMES if k in both), default=None
        ),
        "cap_ratio": ratio,
        "target_cap_ratio": refq,
        "reach_mm": reach,
        "target_reach_mm": refreach,
        "reach_error_mm": abs(reach - refreach)
        if reach is not None and refreach is not None
        else None,
    }


def mapped_outputs(manifest, generation):
    def key(row):
        return row["history"], row["rank"], row["mode"]

    if generation["revision"] != "c08e08923c638fd0cf9721d1e937cf5d2ac86933":
        raise ValueError("Unexpected official editor")
    if len({key(r) for r in manifest["rows"]}) != len(manifest["rows"]):
        raise ValueError("Duplicate registered input")
    outputs = {key(r): r for r in generation["rows"]}
    ready = {key(r) for r in manifest["rows"] if r["relative"] is not None}
    if set(outputs) != ready or len(outputs) != len(generation["rows"]):
        raise ValueError("Incomplete set of supported output entries")
    for source in manifest["rows"]:
        yield source, outputs.get(key(source))


def grade(a):
    expected = read(a.targets / "registered.json")
    reg = read(a.roster / "registration.json")
    assert expected["registry"] == digest(a.roster / "registration.json")
    hashes = {(r["history"], r["rank"]): r["target"] for r in expected["targets"]}
    prepared = read(a.source / "input_manifest.json")
    assert prepared["registry"] == expected["registry"]
    output = read(a.generated / "pilot_outputs.json")
    rows = []
    for inp, r in mapped_outputs(prepared, output):
        h, n, mode = inp["history"], inp["rank"], inp["mode"]
        if r is None:
            rows.extend(
                {
                    "history": h,
                    "rank": n,
                    "mode": mode,
                    "method": m,
                    "status": "input_unavailable",
                }
                for m in ("unchanged", "aipparel")
            )
            continue
        source = a.source / inp["relative"]
        assert digest(source) == inp["source_sha256"]
        targetfile = a.targets / f"{h}{n}.json"
        assert digest(targetfile) == hashes[h, n]
        target = read(targetfile)
        c = reg["cases" if h == "gather" else "published_plain"][n - 1]
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        arm = (
            10
            * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        files = r["predicted_specifications"]
        if len(files) > 1:
            raise ValueError("More than one predicted cut")
        for method, path in (
            ("unchanged", source),
            ("aipparel", a.generated / files[0] if files else None),
        ):
            if path is None:
                outcome = {"status": "missing_specification"}
            else:
                if method == "aipparel" and not path.resolve().is_relative_to(
                    a.generated.resolve()
                ):
                    raise ValueError("Output is outside the generation directory")
                try:
                    doc = read(path)
                    load_garmentcode(doc)
                except (
                    KeyError,
                    ValueError,
                    TypeError,
                    IndexError,
                    ZeroDivisionError,
                ) as error:
                    if method == "unchanged":
                        raise
                    outcome = {"status": "unreadable_" + type(error).__name__}
                else:
                    outcome = assess(doc, target, arm)
            rows.append(dict(history=h, rank=n, mode=mode, method=method, **outcome))
    save(a.scores, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "grade"))
    for name in ("dataset", "snapshot", "roster", "targets"):
        p.add_argument(name, type=Path)
    for name in ("source", "generated", "scores"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    a.targets.mkdir(parents=True, exist_ok=True)
    if a.stage == "register":
        register(a)
    else:
        grade(a)
