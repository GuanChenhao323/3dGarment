"""Replay damaged handoffs against externally published longer-sleeve targets using one target reach."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from adaptive_sleeve_handoff import arcs, pack, width
from archived_sleeve_ratio import joins
from bound_pattern_contour_distance import contour_bounds
from calibrate_external_sleeve_length import predict
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import native_edges
from fit_whole_sleeve_opening import opening
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import pack_class
from sleeve_source_seam_measurements import calibrated_class
from test_paired_release_grading import same_panel, score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

MINIMUM_EDITED_REACH_MM = 50.0

NAMES = tuple(
    f"{side}_sleeve_{half}" for side in ("right", "left") for half in ("f", "b")
)


def measurements(pat, arm):
    try:
        torso = {t[0] for s, t in joins(pat)[1].values()}
    except (KeyError, IndexError, ValueError):
        return None
    out = {}
    for name in NAMES:
        if name not in pat.panels:
            return None
        fit = opening(pat, name, torso, arm)
        if fit is None:
            return None
        panel = pat.panels[name]
        hem = [
            (a, b)
            for a, b in panel.endpoints
            if a not in fit["vertices"]
            and b not in fit["vertices"]
            and abs(panel.vertices[a, 0] - fit["hem_x"]) < 1e-6
            and abs(panel.vertices[b, 0] - fit["hem_x"]) < 1e-6
        ]
        if len(hem) != 1:
            return None
        reach = fit["sign"] * (panel.vertices[fit["near"], 0] - fit["hem_x"])
        out[name] = (reach, arm - fit["span"], fit["sign"], hem[0])
    return out


def translate(panel, delta):
    panel.vertices[:] += delta
    for edge in panel.edges:
        for j in range(1, len(edge.pts) - 1):
            edge.pts[j] = edge.pts[j] + delta
    panel.sync_edges()


def wrist_registered(doc, arm):
    if doc is None:
        return None
    pat = load_garmentcode(doc)
    m = measurements(pat, arm)
    if not m:
        return None
    for name, (_, _, _, hem) in m.items():
        panel = pat.panels[name]
        translate(panel, -panel.vertices[list(hem)].mean(axis=0))
    return replace(pat, panels={k: pat.panels[k] for k in NAMES})


def compare_registered(source, target):
    if (
        source is None
        or target is None
        or not all(same_panel(source.panels[k], target.panels[k]) for k in NAMES)
    ):
        return 0, None
    metric = contour_bounds(source, target)
    return metric["within"], metric["high"]


def lengthen(doc, arm, desired, policy, *, fixed_wrist=False):
    if desired is None:
        return None
    pat = load_garmentcode(doc)
    m = measurements(pat, arm)
    if not m:
        return None
    r, den, _, _ = m["right_sleeve_f"]
    delta = desired - r
    goals = {
        name: x + (delta if policy == "uniform" else delta * d / den)
        for name, (x, d, _, _) in m.items()
    }
    return set_panel_reaches(doc, pat, m, goals, fixed_wrist=fixed_wrist)


def set_panel_reaches(doc, pat, measured, goals, *, fixed_wrist=False):
    if goals.keys() != measured.keys():
        raise ValueError("Expected one length goal per measured sleeve panel")
    for name, (x, _, sign, hem) in measured.items():
        final = max(MINIMUM_EDITED_REACH_MM, goals[name])
        panel = pat.panels[name]
        panel.vertices[list(hem), 0] -= sign * (final - x)
        panel.sync_edges()
        if fixed_wrist:
            translate(panel, [sign * (final - x), 0])
    return native_edges(doc, pat)[0]


def replace_sleeve_geometry(original, donor):
    """Keep the external original and transplant only index-compatible flat sleeve geometry."""
    a, b = (load_garmentcode(x) for x in (original, donor))

    def attachment(pattern):
        return Counter(
            frozenset((s.a, s.b))
            for s in pattern.stitches
            if s.a[0] in NAMES or s.b[0] in NAMES
        )

    if attachment(a) != attachment(b) or not all(
        k in a.panels and k in b.panels and same_panel(a.panels[k], b.panels[k])
        for k in NAMES
    ):
        return None
    out = deepcopy(original)
    for k in NAMES:
        for field in ("vertices", "edges"):
            out["pattern"]["panels"][k][field] = donor["pattern"]["panels"][k][field]
    return out


def methods(a):
    names = ["intact_source", "received", "always_plain", "archived_class"]
    if a.wrist_frame:
        names += ["external_intact", "external_archive"]
    if a.source_rules:
        names += ["external_numeric", "external_fine", "external_coarse"]
    return names


def source_code(path, gather):
    try:
        return pack(path) if gather is None else pack_class(path, gather)
    except ValueError as ex:
        if not any(
            message in str(ex)
            for message in (
                "do not share a feasible cell",
                "cannot be represented by one common fullness cell",
            )
        ):
            raise
        return None


def row_scores(n, h, c, q, a, old, new, work, sp):
    gid = c["gid"]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    src = folder / (sid + "_specification.json")
    if (
        digest(src) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Original changed")
    clean = read(src)
    ext, goal = [{"pattern": p, "properties": clean["properties"]} for p in (old, new)]
    ref = load_garmentcode(ext)
    end = load_garmentcode(goal)
    match = score(clean, ref)
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    m = measurements(end, arm)
    refm = measurements(ref, arm)
    obs = m["right_sleeve_f"][0] if m else None
    oldreach = refm["right_sleeve_f"][0] if refm else None
    inc = work / "received.json"
    donor = native_spec(gid, folder, q)
    incoming = replace_sleeve_geometry(ext, donor) if a.localized else donor
    bits = 0
    if incoming is not None:
        record_json(inc, incoming)
        bits = width(arcs(load_garmentcode(incoming)))
    docs = {"intact_source": clean, "received": incoming}
    messages = {
        "always_plain": "0" * bits,
        "archived_class": source_code(src, h == "gather"),
    }
    declared = {"always_plain": False, "archived_class": h == "gather"}
    if a.wrist_frame:
        external_file = work / "external_source.json"
        record_json(external_file, ext)
        docs["external_intact"] = ext
        messages["external_archive"] = source_code(external_file, h == "gather")
        declared["external_archive"] = h == "gather"
        if a.source_rules:
            messages["external_numeric"] = source_code(external_file, None)
            numeric = messages["external_numeric"]
            declared["external_numeric"] = bool(int(numeric, 2)) if numeric else None
            for method, step in (("external_fine", 0.1), ("external_coarse", 1.0)):
                try:
                    predicted = calibrated_class(ref, step)
                except ValueError as ex:
                    if "Unsupported segmented correspondence" not in str(ex):
                        raise
                    predicted = None
                declared[method] = predicted
                messages[method] = (
                    source_code(external_file, predicted)
                    if predicted is not None
                    else None
                )
        source_registered = wrist_registered(ext, arm)
        target_registered = wrist_registered(goal, arm)
    repaired = {}
    for method, message in messages.items():
        docs[method] = None
        if not message or len(message) != bits:
            continue
        if message not in repaired:
            out = work / ("repair_" + message + ".json")
            repair(inc, message, arm, out, consistent=False)
            repaired[message] = read(out)
        docs[method] = repaired[message]
    for method, doc in docs.items():
        orig = score(doc, ref)
        candidate = score(doc, end)
        if a.wrist_frame:
            srcok, srcerr = compare_registered(
                wrist_registered(doc, arm), source_registered
            )
        desired = obs
        if a.instruction:
            observed = (
                measurements(load_garmentcode(doc), arm) if doc is not None else None
            )
            desired = (
                predict(a.instruction_parameters, observed["right_sleeve_f"][0])
                if observed
                else None
            )
        for policy in ("uniform", "fraction"):
            changed = (
                lengthen(doc, arm, desired, policy, fixed_wrist=a.wrist_frame)
                if doc is not None
                else None
            )
            result = score(changed, end)
            extra = {}
            if a.wrist_frame:
                dstok, dsterr = compare_registered(
                    wrist_registered(changed, arm), target_registered
                )
                extra = {
                    "registered_source_sleeves": srcok,
                    "registered_target_sleeves": dstok,
                    "registered_joint_sleeves": srcok * dstok,
                    "registered_source_max_mm": srcerr,
                    "registered_target_max_mm": dsterr,
                }
            if a.source_rules:
                classification = declared.get(method)
                answer = messages.get(method)
                extra.update(
                    source_gather=int(classification)
                    if classification is not None
                    else None,
                    source_bits=len(answer) if answer else None,
                    source_code=answer,
                )
            yield {
                **extra,
                "rank": n,
                "history": h,
                "external_split": sp,
                "method": method,
                "edit_policy": policy,
                "compatible_donor": int(incoming is not None),
                "source_match": match["full"],
                "source_status": match["status"],
                "source_max_sleeve_mm": match["sleeve_mm"],
                "target_reach_mm": obs,
                "used_reach_mm": desired,
                "old_reach_mm": oldreach,
                "unchanged_target": candidate["full"],
                "repair": orig["full"],
                "supported": int(changed is not None),
                "edit_status": result["status"],
                "edit_sleeve_mm": result["sleeve_mm"],
                "edit_other_mm": result["other_mm"],
                "cap_mm": result["cap_mm"],
                "edit": result["full"],
                "joint": orig["full"] * result["full"],
            }


def run(a):
    if a.source_rules and not (a.external_holdout and a.localized):
        raise ValueError(
            "Source-rule comparison requires localized official test inputs"
        )
    if a.localized and not a.external_holdout:
        raise ValueError("Localized substitutions require the registered external test")
    if a.instruction:
        if not a.external_holdout or not a.wrist_frame:
            raise ValueError(
                "Use the disjoint official test registration for the instruction-only study"
            )
        cfg = read(a.instruction)
        if cfg["n_train"] != 54 or cfg["measured"] != 54:
            raise ValueError("Expected the training-only length calibration")
        a.instruction_parameters = cfg["parameters"]
    reg = a.study / "registration.json"
    meta = read(reg)
    g = meta["cases"]
    p = meta["published_plain"]
    if a.external_holdout:
        if (
            not a.wrist_frame
            or meta["protocol"] != digest(a.study / "protocol.json")
            or not (0 < len(g) <= 12 and 0 < len(p) <= 12)
        ):
            raise ValueError(
                "Expected registered external test group and wrist-frame method"
            )
    elif meta["start_after"] != 2699 or len(g) != 41 or len(p) != 159:
        raise ValueError("Unexpected roster")
    wanted = {}
    for h, group in (("gather", g), ("plain", p)):
        for n, c in enumerate(group, 1):
            sid = c["gid"].split("__")[-1]
            wanted[sid] = (
                n,
                h,
                c,
                1.0 if h == "gather" else g[(n - 1) % len(g)]["truth"],
            )
    if len(wanted) != len(g) + len(p):
        raise ValueError("Nonunique designs")
    tab = str(a.snapshot / "gcd-mm.parquet")
    split = read(a.snapshot / "garmentcodedata_datasplit.json")
    paths = {v: k for k, values in split.items() for v in values}
    con = duckdb.connect(config={"threads": 1})
    con.execute("CREATE TEMP TABLE wanted(idx VARCHAR PRIMARY KEY)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(k,) for k in wanted])
    meta_rows = con.execute(
        "SELECT idx,edit_instruction FROM read_parquet(?) JOIN wanted USING(idx)", [tab]
    ).fetchall()
    counts = Counter(k for k, _ in meta_rows)
    included = {
        k for k, t in meta_rows if counts[k] == 1 and t == "Make the sleeves longer."
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registration": digest(reg),
            "script": digest(Path(__file__)),
            "matched": len(included),
            "unique_with_instruction": sum(
                counts[k] == 1 and bool(t) for k, t in meta_rows
            ),
            "fixed_wrist": a.wrist_frame,
            "instruction_only": digest(a.instruction) if a.instruction else None,
            "localized_substitution": a.localized,
            "source_rules": a.source_rules,
            "source": "independent published before/after paper",
            "target_input": (
                "no target measurement; fitted training rule on repaired input"
                if a.instruction
                else "one measured right-front underarm reach in mm, used identically across policies; target paper otherwise used only for scoring"
            ),
            "order": "by roster rank, one row each per policy; all unmatched and unsupported counts retained",
        },
    )
    if a.external_holdout and included != set(wanted):
        raise ValueError("Incomplete external test matching")
    if not included:
        raise ValueError("No edits")
    if a.pilot:
        included = set(sorted(included, key=lambda k: wanted[k][2]["ordinal"])[:4])
    con.execute("CREATE TEMP TABLE chosen(idx VARCHAR PRIMARY KEY)")
    con.executemany("INSERT INTO chosen VALUES (?)", [(k,) for k in sorted(included)])
    data = con.execute(
        "SELECT idx, pattern, edited_pattern FROM read_parquet(?, file_row_number=true) JOIN chosen USING(idx) ORDER BY file_row_number",
        [tab],
    )
    rows = []
    seen = set()
    sig = digest(a.out / "protocol.json")
    while chunk := data.fetchmany(1):
        k, old, new = chunk[0]
        if k in seen:
            raise ValueError("Repeated pair")
        seen.add(k)
        n, h, c, q = wanted[k]
        sp = paths.get("/".join(c["gid"].split("__")), "unassigned")
        stamp = a.out / f"{h}{n}.json"
        if not stamp.exists():
            if old and new:
                with TemporaryDirectory(dir=a.out) as td:
                    res = list(
                        row_scores(
                            n,
                            h,
                            c,
                            q,
                            a,
                            json.loads(old),
                            json.loads(new),
                            Path(td),
                            sp,
                        )
                    )
            else:
                res = [
                    {
                        "rank": n,
                        "history": h,
                        "external_split": sp,
                        "method": method,
                        "edit_policy": policy,
                        "source_match": 0,
                        "source_status": "missing_external_pair",
                        "repair": 0,
                        "supported": 0,
                        "edit": 0,
                        "joint": 0,
                    }
                    for method in methods(a)
                    for policy in ("uniform", "fraction")
                ]
            record_json(stamp, {"protocol": sig, "rows": res})
        stored = read(stamp)
        if (
            stored["protocol"] != sig
            or {(r["method"], r["edit_policy"]) for r in stored["rows"]}
            != {(m, p) for m in methods(a) for p in ("uniform", "fraction")}
            or len(stored["rows"]) != 2 * len(methods(a))
        ):
            raise ValueError("Incomplete edit")
        rows.extend(stored["rows"])
    if seen != included:
        raise ValueError("Missing rows")
    save(a.out / ("pilot4.csv" if a.pilot else "scores.csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "snapshot", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--source-rules",
        action="store_true",
        help="Compare declared intent with numerical and calibrated source-only rules using the same bit budget",
    )
    p.add_argument(
        "--wrist-frame",
        action="store_true",
        help="Hold each wrist fixed in local paper coordinates, include the external intact originals, and score sleeve outlines after wrist registration.",
    )
    p.add_argument("--external-holdout", action="store_true")
    p.add_argument(
        "--localized",
        action="store_true",
        help="Substitute only four sleeves on the external original, preserving other panels and stitches",
    )
    p.add_argument(
        "--instruction",
        type=Path,
        help="Use a training-only length rule instead of any target measurement",
    )
    run(p.parse_args())
