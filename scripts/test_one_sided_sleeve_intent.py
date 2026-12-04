"""Probe whether a surviving opposite sleeve plus one source class bit recovers a native edit."""

import argparse
import csv
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from audit_published_sleeve_substitutions import sleeve_geometry
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from register_paired_sleeve_bodies import load_yaml
from repair_mirrored_sleeve_sides import evaluate_mirrors
from sleeve_source_seam_measurements import calibrated_class
from test_external_sleeve_length_handoffs import NAMES
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative
from test_template_sleeve_repair import source_value
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode

SIDES = ("left", "right")
METHODS = (
    "unchanged",
    "trust_left",
    "trust_right",
    "received_ruler",
    "query_when_split",
    "source_model_bit",
    "source_ruler_bit",
    "source_model_packet",
    "declared_ratio",
)


def combine(left, right):
    """Take left boundaries from one compatible paper, right boundaries from the other."""
    if left is None or right is None:
        return None
    joined = sleeve_geometry(left, right)
    if joined is not None:
        for k in NAMES:
            if k.startswith("left_"):
                joined["pattern"]["panels"][k] = deepcopy(left["pattern"]["panels"][k])
    return joined


def side_evidence(doc):
    p = load_garmentcode(doc)
    geo = canonical(p)
    lens = oriented_lengths(geo)
    edges = cap_edges(geo)
    truth, q = {}, {}
    for s in SIDES:
        vals = [lens[edges[s, t]] for t in ("f", "b")]
        q[s] = max(1.0, min(1.2, sum(x for x, y in vals) / sum(y for x, y in vals)))
        truth[s] = calibrated_class(p, 0.1, side=s)
    return truth, q, calibrated_class(p, 0.1)


def select(policy, by_side, qs, whole, model, ruler, packet, declared):
    split = by_side["left"] != by_side["right"]
    if policy.startswith("trust_"):
        side = policy.removeprefix("trust_")
        return by_side[side], qs[side] if by_side[side] else 1.0, 0
    if policy == "source_model_packet":
        return model, packet[0], packet[1]
    if policy == "declared_ratio":
        return declared > 1.0, declared, None
    if policy == "query_when_split":
        flag, bits = (ruler, 1) if split else (whole, 0)
    elif policy == "source_model_bit":
        flag, bits = model, int(model is not None)
    elif policy == "source_ruler_bit":
        flag, bits = ruler, 1
    elif policy == "received_ruler":
        flag, bits = whole, 0
    else:
        raise ValueError("Unknown receiver")
    # For a gathered source retain the evidence from the fullest surviving side.
    return flag, None if flag is None else max(qs.values()) if flag else 1.0, bits


def evaluate(a, n, h, c, info, archive):
    f = a.dataset.joinpath(*c["gid"].split("__"))
    src = f / (f.name + "_specification.json")
    rp = Path(info["receipt"])
    if (
        digest(src) != c["spec"]
        or digest(rp) != info["paper_digest"]
        or digest(f / (f.name + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Changed registered cut or program")
    source = read(src)

    @lru_cache(None)
    def draft(q):
        if q is None or not 1.0 <= q <= 1.2:
            raise ValueError("Receiver must specify a valid fullness")
        return native_spec(c["gid"], f, q)

    base = native_spec(c["gid"], f, None)
    local = relative(source, base, read(rp))
    expected = float(c["truth"]) if h == "gather" else 1.0
    target = (
        relative(source, base, draft(min(1.2, expected + 0.05)))
        if h == "gather"
        else source
    )
    sourceflag = calibrated_class(load_garmentcode(source), 0.1)
    flag = {"": None, "0": False, "1": True}[archive["selected"]]
    msg = archive["emitted_symbol"]
    packet = (source_value(msg, flag), len(msg))
    if msg and len(msg) != width(arcs(load_garmentcode(source))):
        raise ValueError("Packet width mismatch")
    arm = (
        10 * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"]["arm_length"]
        if a.mirrored
        else None
    )
    true_cut = load_garmentcode(source)
    true_edit = load_garmentcode(target) if target is not None else None
    rows = []
    for damage, inc in (
        ("intact", source),
        ("left", combine(local, source)),
        ("right", combine(source, local)),
        ("both", local),
    ):
        evidence = side_evidence(inc) if inc is not None else None
        if a.mirrored:
            actions = evaluate_mirrors(
                inc,
                evidence,
                true_cut,
                true_edit,
                arm,
                sourceflag,
                flag,
                packet,
                expected,
                a.out,
                METHODS,
            )
            rows.extend(dict(rank=n, history=h, damage=damage, **x) for x in actions)
            continue
        unchanged = (
            score(inc, true_cut),
            score(inc, true_edit) if true_edit is not None else {"full": 0},
        )
        start = (
            combine(draft(evidence[1]["left"]), draft(evidence[1]["right"]))
            if evidence
            else None
        )
        cache = {}
        for policy in METHODS:
            selected = q = bits = None
            result = None
            if policy == "unchanged":
                result = unchanged
            elif evidence:
                classes, qs, whole = evidence
                selected, q, bits = select(
                    policy, classes, qs, whole, flag, sourceflag, packet, expected
                )
                if selected is not None:
                    key = (q, selected)
                    if key not in cache:
                        fixed = (
                            relative(inc, start, draft(q))
                            if start is not None
                            else None
                        )
                        edit = (
                            relative(fixed, draft(q), draft(min(1.2, q + 0.05)))
                            if fixed is not None and selected
                            else fixed
                        )
                        cache[key] = (
                            score(fixed, true_cut),
                            score(edit, true_edit)
                            if target is not None
                            else {"full": 0},
                        )
                    result = cache[key]
            good, edit = (
                tuple(int(r["full"]) for r in result) if result is not None else (0, 0)
            )
            rows.append(
                {
                    "rank": n,
                    "history": h,
                    "damage": damage,
                    "method": policy,
                    "available": int(inc is not None),
                    "selected": None if selected is None else int(selected),
                    "source_bits": bits,
                    "target_q": q,
                    "left_reads_gather": None
                    if evidence is None
                    else int(evidence[0]["left"]),
                    "right_reads_gather": None
                    if evidence is None
                    else int(evidence[0]["right"]),
                    "repair": good,
                    "edit": edit,
                    "joint": good * edit,
                }
            )
    return rows


def run(a):
    frozen = read(a.frozen / "protocol.json")
    if frozen["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed enrollment")
    receipts = {
        (r["rank"], r["history"]): r
        for r in frozen["cases"].values()
        if r["condition"] == "substituted"
    }
    scores = a.frozen / "ease_scores.csv"
    with scores.open() as f:
        packets = {
            (int(r["rank"]), r["history"]): r
            for r in csv.DictReader(f)
            if r["condition"] == "intact" and r["method"] == "model_upper"
        }
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": frozen["source"],
            "frozen": digest(a.frozen / "protocol.json"),
            "packets": digest(scores),
            "code": digest(Path(__file__)),
            "methods": list(METHODS),
            **(
                {
                    "mirror_receiver": digest(
                        Path(__file__).with_name("repair_mirrored_sleeve_sides.py")
                    )
                }
                if a.mirrored
                else {}
            ),
        },
    )
    all_rows = []
    for n, h, c, _ in roster(a):
        if a.pilot and n > 2:
            continue
        p = a.out / f"{n:02}_{h}.csv"
        if not p.exists():
            rows = evaluate(a, n, h, c, receipts[n, h], packets[n, h])
            with TemporaryDirectory(dir=a.out) as td:
                t = Path(td) / "case.csv"
                save(t, rows)
                t.replace(p)
        with p.open() as f:
            all_rows.extend(csv.DictReader(f))
    dest = a.out / ("pilot.csv" if a.pilot else "all.csv")
    if not dest.exists():
        save(dest, all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "frozen", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--mirrored", action="store_true")
    run(parser.parse_args())
