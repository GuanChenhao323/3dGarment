"""Use a known drafting template and a source ratio packet to transport sleeve changes on the receipt."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

from archived_sleeve_ratio import bounds
from audit_published_sleeve_substitutions import grade, sleeve_geometry
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from execute_published_sleeve_photo_decisions import encoded
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from sleeve_source_seam_measurements import calibrated_class
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def edits(received, draft, q_in, q_source, gather, direct):
    """The editing interface receives the damaged cut and explicitly supplied scalar controls."""
    if received is None or q_source is None:
        return None, None
    current = draft(q_source)
    cut = (
        sleeve_geometry(received, current)
        if direct
        else relative(received, draft(q_in), current)
    )
    if cut is None or not gather:
        return cut, cut
    wanted = draft(min(1.2, q_source + 0.05))
    edit = sleeve_geometry(cut, wanted) if direct else relative(cut, current, wanted)
    return cut, edit


def source_value(msg, flag):
    if not msg:
        if flag is not None:
            raise ValueError("A decision lacks its recorded ratio")
        return None
    if flag is None or set(msg) - {"0", "1"}:
        raise ValueError("Invalid frozen source packet")
    cells = bounds(len(msg), reserve_plain=True)
    i = int(msg, 2)
    return (cells[i] + cells[i + 1]) / 2


def case(a, n, h, c, intervention, info, packet):
    f = a.dataset.joinpath(*c["gid"].split("__"))
    src = f / (f.name + "_specification.json")
    rp = Path(info["receipt"])
    if (
        digest(src) != c["spec"]
        or digest(f / (f.name + "_design_params.yaml")) != c["design"]
        or digest(rp) != info["paper_digest"]
    ):
        raise ValueError("Different paper or template")

    @lru_cache(None)
    def draft(q):
        if q is None or not 1.0 <= q <= 1.2:
            raise ValueError("Always override the template fullness before drafting")
        return native_spec(c["gid"], f, q)

    source = read(src)
    whole = read(rp)
    q0 = c["truth"] if h == "gather" else 1.0
    base = native_spec(c["gid"], f, None)
    future = draft(min(1.2, q0 + 0.05)) if h == "gather" else source
    localized = relative(source, base, whole)
    local_goal = relative(source, base, future) if h == "gather" else source
    flag = {"": None, "1": True, "0": False}[packet["selected"]]
    q_source = source_value(packet["emitted_symbol"], flag)
    if a.source_ruler:
        ruler_flag = calibrated_class(load_garmentcode(source), 0.1)
        ruler_q = source_value(encoded(src, ruler_flag), ruler_flag)
    rows = []
    for v, inc, tgt in (("whole", whole, future), ("relative", localized, local_goal)):
        q_in = (
            None
            if inc is None
            else max(1.0, min(1.2, ratio(canonical(load_garmentcode(inc)))))
        )
        methods = [
            ("redraw", True, q_in, q_source, flag),
            ("transport", False, q_in, q_source, flag),
            ("transport_exact_source", False, q_in, q0, h == "gather"),
            ("transport_exact_both", False, intervention, q0, h == "gather"),
        ]
        if a.source_ruler:
            methods.extend(
                [
                    ("ruler_redraw", True, q_in, ruler_q, ruler_flag),
                    ("ruler_transport", False, q_in, ruler_q, ruler_flag),
                    ("unchanged", False, None, None, None),
                ]
            )
        for method, direct, received_q, archived_q, gather in methods:
            if method == "unchanged":
                cut = edit = inc
            else:
                cut, edit = edits(inc, draft, received_q, archived_q, gather, direct)
            for stage, doc, ref in (("repair", cut, source), ("edit", edit, tgt)):
                grade(rows, n, h, method, stage, doc, ref)
                rows[-1].update(receipt=v, source_q=archived_q, received_q=received_q)
    return rows


def main(a):
    proto = read(a.frozen / "protocol.json")
    score = a.frozen / "ease_scores.csv"
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Different registry")
    with score.open() as f:
        packets = {
            (int(r["rank"]), r["history"]): r
            for r in csv.DictReader(f)
            if r["method"] == "model_upper" and r["condition"] == "intact"
        }
    cases = {
        (r["rank"], r["history"]): r
        for r in proto["cases"].values()
        if r["condition"] == "substituted"
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": proto["source"],
            "protocol": digest(a.frozen / "protocol.json"),
            "packets": digest(score),
            "script": digest(Path(__file__)),
            "pilot_ranks": 2,
            **({"source_ruler": True} if a.source_ruler else {}),
        },
    )
    all_rows = []
    for n, h, c, q in roster(a):
        if a.pilot and n > 2:
            break
        p = a.out / f"{n:02}_{h}.csv"
        if not p.exists():
            rows = case(a, n, h, c, q, cases[n, h], packets[n, h])
            with TemporaryDirectory(dir=a.out) as td:
                t = Path(td) / "scores.csv"
                save(t, rows)
                t.replace(p)
        with p.open() as f:
            all_rows.extend(csv.DictReader(f))
    dest = a.out / ("pilot.csv" if a.pilot else "all.csv")
    if not dest.exists():
        save(dest, all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--source-ruler", action="store_true")
    main(p.parse_args())
