"""Separate hidden length information from execution of the sleeve and cuff length rules."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from decode_published_plain_length_collisions import packet
from edit_clamped_sleeve_and_cuff import cuff_geometry, edit
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from encode_sleeve_cuff_branch import grade_archives
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from probe_published_plain_sleeve_reach import table
from register_paired_sleeve_bodies import load_yaml
from resolve_plain_sleeve_reach import right_front
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster

from sewable.core.pattern import load_garmentcode

INPUTS = ("source_cut", "midpoint", "interactive3")
METHODS = (
    "unchanged",
    "linear",
    "paper",
    "length_only",
    "limit_only",
    "both",
    "both_fixed_cuff",
)


def restored(w, donor, source, arm, old):
    p = w / "received.json"
    p.write_text(json.dumps(donor))
    mid = w / "mid.json"
    kw = {"absolute": True, "program_bounds": True}
    interval = (
        edit_file(p, mid, arm, 1, **kw).get("right_sleeve_f", {}).get("interval_mm")
    )
    code = None
    bounds = None
    if interval and interval[1] - interval[0] > 6:
        observed = right_front(load_garmentcode(source), arm)
        if observed:
            bounds, code, _, _ = packet("interactive3", observed[0], interval)
    if old["sent"] != ("" if code is None else str(code)):
        raise ValueError("Different archived reply")
    guided = mid
    if bounds is not None:
        guided = w / "guided.json"
        edit_file(
            p, guided, arm, 1, **kw, plain_reach_range_mm=bounds, project_evidence=True
        )
    return {"source_cut": source, "midpoint": read(mid), "interactive3": read(guided)}


def run(a):
    ro = read(a.frozen / "protocol.json")
    if ro["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed frozen cohort")
    regs = {
        r["rank"]: r
        for r in ro["cases"].values()
        if r["history"] == "plain" and r["condition"] == "substituted"
    }
    valid = {int(r["rank"]) for r in table(a.collision_screen) if r["legal"] == "1"}
    old = {
        (int(r["rank"]), r["history"], r["method"]): r
        for r in table(a.actions)
        if r["anchor"] == "wrist" and r["method"] in INPUTS
    }
    if set(old) != {
        (n, h, m) for n in valid for h in ("shorter", "longer") for m in INPUTS
    }:
        raise ValueError("Incomplete previous execution")
    if bool(a.archive_bits) != bool(a.parameter_grades):
        raise ValueError(
            "Archive grading requires exact-parameter control scores and at least one budget"
        )
    controls = (
        {
            (int(r["rank"]), r["history"], r["input"], r["method"]): r
            for r in table(a.parameter_grades)
        }
        if a.parameter_grades
        else {}
    )
    rows = []
    for n, h, c, q in roster(a):
        if h != "plain" or n not in valid:
            continue
        d = a.dataset.joinpath(*c["gid"].split("__"))
        yf = d / (d.name + "_design_params.yaml")
        if (
            digest(yf) != c["design"]
            or digest(d / (d.name + "_specification.json")) != c["spec"]
        ):
            raise ValueError("Changed source")
        cfg = load_yaml(yf)["design"]
        if cfg["left"]["enable_asym"]["v"]:
            raise ValueError("The registered study uses symmetric programs")
        sleeve = cfg["sleeve"]
        k = sleeve["length"]["v"]
        arm = (
            10
            * load_yaml(d / (d.name + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        limit = sleeve["cuff"]["cuff_len"]["v"] * arm
        reg = regs[n]
        ref = Path(reg["receipt"])
        if digest(ref) != reg["paper_digest"]:
            raise ValueError("Changed frozen substitution")
        registered_spec(ref, native_spec(c["gid"], d, q))
        for history, offset in (("shorter", -0.04), ("longer", 0.04)):
            length = k + offset
            donor = native_spec(c["gid"], d, q, length_multiplier=length / k)
            src = native_spec(c["gid"], d, None, length_multiplier=length / k)
            wanted = load_garmentcode(
                native_spec(c["gid"], d, None, length_multiplier=(length + 0.05) / k)
            )
            with TemporaryDirectory(dir=a.output.parent) as td:
                docs = restored(
                    Path(td), donor, src, arm, old[n, history, "interactive3"]
                )
            if a.archive_bits:
                names = ("source_cut", "interactive3")
                prior = {
                    (name, method): controls[n, history, name, method]
                    for name in names
                    for method in ("both", "paper")
                }
                rp = {
                    name: score(docs[name], load_garmentcode(src))["full"]
                    for name in names
                }
                if any(
                    rp[name] != int(old[n, history, name]["repair"]) for name in names
                ):
                    raise ValueError("Changed archived repair")
                goals = {
                    0.05: wanted,
                    0.025: load_garmentcode(
                        native_spec(
                            c["gid"], d, None, length_multiplier=(length + 0.025) / k
                        )
                    ),
                }
                pieces, _ = cuff_geometry(load_garmentcode(src))
                outcomes = grade_archives(
                    docs,
                    goals,
                    prior,
                    rp,
                    arm,
                    length,
                    sleeve["cuff"]["cuff_len"]["v"],
                    bool(pieces),
                    sleeve["length"]["range"],
                    sleeve["cuff"]["cuff_len"]["range"],
                    a.archive_bits,
                    use_cells=a.use_length_cells,
                )
                rows.extend(
                    {"rank": n, "history": history, **item} for item in outcomes
                )
                continue
            for name, doc in docs.items():
                base = old[n, history, name]
                rp = score(doc, load_garmentcode(src))
                if rp["full"] != int(base["repair"]):
                    raise ValueError("Changed repair")
                m = measurements(load_garmentcode(doc), arm)
                for policy in METHODS:
                    audit = {}
                    if policy == "unchanged":
                        out = doc
                    elif policy == "linear":
                        out = (
                            None
                            if not m
                            else lengthen(
                                doc,
                                arm,
                                m["right_sleeve_f"][0] + 0.05 * m["right_sleeve_f"][1],
                                "fraction",
                                fixed_wrist=True,
                            )
                        )
                    else:
                        out, audit = edit(
                            doc,
                            arm,
                            0.05,
                            stored_length=length
                            if policy in ("length_only", "both", "both_fixed_cuff")
                            else None,
                            stored_limit=limit
                            if policy in ("limit_only", "both", "both_fixed_cuff")
                            else None,
                            resize=policy != "both_fixed_cuff",
                        )
                    g = score(out, wanted)
                    if policy == "linear" and (
                        g["full"] != int(base["edit"])
                        or (
                            g["sleeve_mm"] is not None
                            and abs(g["sleeve_mm"] - float(base["edit_upper_mm"]))
                            > 1e-5
                        )
                    ):
                        raise ValueError("Different previous edit")
                    rows.append(
                        dict(
                            rank=n,
                            history=history,
                            input=name,
                            method=policy,
                            cuff=sleeve["cuff"]["type"]["v"],
                            source_parameter=length,
                            status=g["status"],
                            repair=rp["full"],
                            edit=g["full"],
                            joint=rp["full"] * g["full"],
                            sleeve_upper_mm=g["sleeve_mm"],
                            other_upper_mm=g["other_mm"],
                            cap_mm=g["cap_mm"],
                            **{
                                key: audit.get(key)
                                for key in (
                                    "k_used",
                                    "band_mm",
                                    "next_band_mm",
                                    "right_reach_mm",
                                    "next_right_reach_mm",
                                )
                            },
                        )
                    )
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "scores.csv"
        with p.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "collision_screen", "actions", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--archive-bits", type=int, nargs="+")
    p.add_argument("--use-length-cells", action="store_true")
    p.add_argument("--parameter-grades", type=Path)
    run(p.parse_args())
