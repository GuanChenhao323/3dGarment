"""Does an editor change only intentionally gathered sleeves when the next request is semantic?"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, pack, width
from archived_sleeve_ratio import bounds, decode, joins
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import class_from_tape, emphasize, pack_class
from sleeve_source_seam_measurements import calibrated_class, features, guarded_class
from test_paired_release_grading import comparable
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode


def separate(a, b):
    eb = joins(b)[1]
    ea = joins(a)[1]
    cap = max(abs(a.edge(ea[k][0]).length() - b.edge(eb[k][0]).length()) for k in ea)
    if not comparable(a, b):
        return cap, None
    outline = contour_bounds(a, b)
    return max(cap, outline["low"]), max(cap, outline["high"])


def score_cut(path, target, released):
    doc = read(path)
    if released and not comparable(load_garmentcode(doc), target):
        return 0, "different_topology"
    return passes_cut(doc, target), "scored"


def case(n, c, dat, w, calibrated=False, released=False, validation=False):
    gid = c["gid"]
    folder = dat.joinpath(*gid.split("__"))
    sid = folder.name
    if (
        digest(folder / (sid + "_specification.json")),
        digest(folder / (sid + "_design_params.yaml")),
    ) != (c["spec"], c["design"]):
        raise ValueError("Registered source changed")
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    papers = {}
    src = {}
    future = {}
    messages = {}
    asked = {}
    for h, q in [("plain", 1.0), ("gather", c["truth"])]:
        p = w / (h + ".json")
        doc = (
            read(folder / (sid + "_specification.json"))
            if released and h == "gather"
            else native_spec(gid, folder, q)
        )
        p.write_text(json.dumps(doc))
        papers[h] = p
        src[h] = load_garmentcode(doc)
        future[h] = (
            src[h]
            if h == "plain"
            else load_garmentcode(native_spec(gid, folder, min(1.2, q + 0.05)))
        )
        encoders = [
            ("old", None),
            ("declared", h == "gather"),
            ("measured", class_from_tape(src[h])),
        ]
        if validation:
            encoders = [("old", None), ("declared", h == "gather")]
            try:
                reading = next(
                    x
                    for x in features(src[h])
                    if x["measure"] == "full" and x["round_mm"] == 0.1
                )
                answer = guarded_class(reading["mean_excess_mm"], reading["segments"])
                asked[h] = int(answer is None)
                encoders += [
                    ("fine", calibrated_class(src[h], 0.1)),
                    ("guarded", (h == "gather") if answer is None else answer),
                ]
            except ValueError as ex:
                if str(ex) != "Unsupported segmented correspondence":
                    raise
                asked[h] = 1
                messages[h, "fine"] = None
                encoders.append(("guarded", h == "gather"))
        elif calibrated or released:
            encoders = [
                ("old", None),
                ("fine", calibrated_class(src[h], 0.1)),
                ("coarse", calibrated_class(src[h], 1.0)),
            ]
        if released and not validation:
            encoders.append(("declared", h == "gather"))
        for label, flag in encoders:
            try:
                messages[h, label] = pack(p) if flag is None else pack_class(p, flag)
            except ValueError as exc:
                if not (
                    "cannot be represented" in str(exc)
                    or "do not share a feasible cell" in str(exc)
                ):
                    raise
                messages[h, label] = None
    low, high = separate(future["plain"], future["gather"])
    for view, inc in papers.items():
        cuts = {}
        outputs = {}
        first = {}
        second = {}
        for h in papers:
            methods = (
                "received_only",
                "paper_class",
                "old_code",
                "old_interval",
                "extra_bit",
                "declared",
                "measured",
                "exact_edit",
            )
            if validation:
                methods = (
                    "received_only",
                    "paper_class",
                    "old_code",
                    "declared",
                    "fine",
                    "guarded",
                )
            elif calibrated:
                methods = ("fine", "coarse")
            elif released:
                methods = ("old_code", "declared", "fine", "coarse")
            for method in methods:
                key = (
                    method
                    if method in ("declared", "measured", "fine", "coarse", "guarded")
                    else "old"
                )
                msg = messages[h, key]
                use = method != "received_only"
                bits = 0 if not use else width(arcs(src[h]))
                applied = None
                ok = not use or (msg is not None and len(msg) == width(arcs(src[view])))
                kept = rp = ed = 0
                first_status = second_status = "unsupported_message"
                if ok:
                    cut = inc
                    if use:
                        consistency = method not in (
                            "declared",
                            "measured",
                            "old_interval",
                            "fine",
                            "coarse",
                            "guarded",
                        )
                        sig = msg, consistency
                        if sig not in cuts:
                            cut = w / f"{view}_repaired{len(cuts)}.json"
                            repair(inc, msg, arm, cut, consistent=consistency)
                            cuts[sig] = cut
                        cut = cuts[sig]
                    if method in ("received_only", "paper_class"):
                        applied = (
                            decode(
                                bounds(max(bits, 3), reserve_plain=True),
                                0,
                                arcs(load_garmentcode(read(cut))),
                            )
                            is not None
                        )
                    elif method in ("extra_bit", "exact_edit"):
                        applied = h == "gather"
                    else:
                        applied = bool(int(msg, 2))
                    coefficient = (
                        (c["truth"] if h == "gather" else 1.0)
                        if method == "exact_edit"
                        else None
                    )
                    token = cut, applied, coefficient
                    if token not in outputs:
                        dst = w / f"{view}_edited{len(outputs)}.json"
                        emphasize(cut, arm, dst, applied, authored_q=coefficient)
                        outputs[token] = dst
                    if (cut, h) not in first:
                        first[cut, h] = score_cut(cut, src[h], released)
                    if (token, h) not in second:
                        second[token, h] = score_cut(
                            outputs[token], future[h], released
                        )
                    rp, first_status = first[cut, h]
                    ed, second_status = second[token, h]
                    kept = int(cut.read_bytes() == inc.read_bytes())
                yield {
                    **(
                        {
                            "asked_at_source": asked[h]
                            if method == "guarded"
                            else int(method == "declared")
                        }
                        if validation
                        else {}
                    ),
                    "rank": n,
                    "receipt": view,
                    "history": h,
                    "method": method,
                    "bits": bits + (method == "extra_bit"),
                    "authored_numeric": int(method == "exact_edit"),
                    "symbol": msg if use else None,
                    "supported": int(ok),
                    "selected": int(applied) if ok else None,
                    "kept": kept,
                    "correct_class": int(ok and applied == (h == "gather")),
                    "repair_status": first_status,
                    "edit_status": second_status,
                    "repair": rp,
                    "edit": ed,
                    "joint": rp * ed,
                    "old_collision": int(
                        messages["plain", "old"] == messages["gather", "old"]
                        and messages["plain", "old"] is not None
                    ),
                    "target_lower_mm": low,
                    "target_upper_mm": high,
                }


def run(a):
    reg = a.study / "registration.json"
    meta = read(reg)
    if a.declared_window:
        if (
            meta["start_after"] != 2699
            or meta["screened"] != 1200
            or meta["protocol"] != digest(a.study / "protocol.json")
        ):
            raise ValueError("Expected registered declaration-only eligibility window")
    elif meta["start_after"] not in (
        (229, 2467, 983) if a.released_gather else (229, 2467)
    ):
        raise ValueError("Expected frozen comparison roster")
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / "protocol.json"
    record_json(
        p,
        {
            "roster": digest(reg),
            "calibrated": a.calibrated,
            "declared_window": a.declared_window,
            "released_gather": a.released_gather,
            "measurement": digest(
                Path(__file__).with_name("sleeve_source_seam_measurements.py")
            ),
            "scorer": digest(Path(__file__)),
            "editor": digest(Path(__file__).with_name("semantic_sleeve_edit.py")),
            "repair": digest(Path(__file__).with_name("edit_saved_sleeve_request.py")),
            "request": "apply +0.05 only to intentionally gathered sources, capped at 1.2",
        },
    )
    sig = digest(p)
    rows = []
    for n, c in enumerate(meta["cases"], 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                r = list(
                    case(
                        n,
                        c,
                        a.dataset,
                        Path(td),
                        calibrated=a.calibrated,
                        released=a.released_gather,
                        validation=a.declared_window,
                    )
                )
            record_json(dest, {"protocol": sig, "rows": r})
        rec = read(dest)
        if rec["protocol"] != sig or len(rec["rows"]) != (
            24
            if a.declared_window
            else 16
            if a.released_gather
            else 8
            if a.calibrated
            else 32
        ):
            raise ValueError("Incomplete semantic cohort")
        rows.extend(rec["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--calibrated",
        action="store_true",
        help="Only compare the frozen fine and coarse source measurements",
    )
    p.add_argument(
        "--released-gather",
        action="store_true",
        help="Use the independent published gather as source and repair target, comparing old, authored, fine, and coarse archives",
    )
    p.add_argument(
        "--declared-window",
        action="store_true",
        help="Use the fixed 1200-design window without filtering on observed seam excess",
    )
    a = p.parse_args()
    if a.calibrated and (a.released_gather or a.declared_window):
        p.error("Choose a single experiment")
    run(a)
