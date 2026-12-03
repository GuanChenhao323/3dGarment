"""Use the same saved sleeve and message for distinct editing requests on a new official cohort."""

import argparse
import json
import shutil
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from adaptive_sleeve_handoff import arcs, continue_edit, pack, restore, width
from archived_sleeve_ratio import bounds, decode
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from redistribute_sleeve_cap_segments import redistribute
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def goal(q, edit):
    if edit == "plus10":
        return 1.1 * q
    if edit == "half_excess":
        return 1 + (q - 1) / 2
    if edit == "double_excess":
        return min(1.2, 1 + 2 * (q - 1))
    raise ValueError("Unsupported request")


def numeric_grid(bits, family):
    if family == "uniform":
        cells = bounds(bits)
        return cells, [(a + b) / 2 for a, b in pairwise(cells)]
    if family != "endpoints":
        raise ValueError("Unexpected codebook")
    levels = [1 + i / (5 * ((1 << bits) - 1)) for i in range(1 << bits)]
    return [1.0, *[(a + b) / 2 for a, b in pairwise(levels)], 1.2], levels


def score(c, n, data, w, comparators=False):
    gid = c["gid"]
    folder = data.joinpath(*gid.split("__"))
    stem = folder.name
    if any(
        digest(folder / (stem + ext)) != c[k]
        for ext, k in (
            ("_design_params.yaml", "design"),
            ("_specification.json", "spec"),
        )
    ):
        raise ValueError("Frozen source changed")
    arm = (
        10
        * yaml.safe_load((folder / (stem + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    qs = {"plain": 1.0, "gather": c["truth"]}
    edits = ("plus10", "half_excess", "double_excess")
    paths = {}
    geoms = {}
    ref = {}
    messages = {}
    for h, q in qs.items():
        doc = native_spec(gid, folder, q)
        p = w / (h + ".json")
        p.write_text(json.dumps(doc))
        paths[h] = p
        geoms[h] = load_garmentcode(doc)
        try:
            messages[h] = pack(p)
        except ValueError as exc:
            if "cannot be represented" not in str(exc):
                raise
            messages[h] = None
        for e in edits:
            ref[h, e] = load_garmentcode(native_spec(gid, folder, goal(q, e)))
    for receipt, inc in paths.items():
        observed = arcs(geoms[receipt])
        for h, truth in qs.items():
            msg = messages[h]
            cache = {}
            tag = f"{receipt}_{h}"
            methods = ("retain", "paper", "message", "supplied")
            if comparators:
                methods = (
                    "paper",
                    "message",
                    "uniform_paper",
                    "uniform_message",
                    "endpoints_paper",
                    "endpoints_message",
                )
            for m in methods:
                msg = messages[h]
                cells = None
                cut = inc
                ok = True
                if m in ("paper", "message"):
                    cut = w / (tag + "_archive.json")
                    if msg is None:
                        ok = False
                    elif not cut.exists():
                        try:
                            restore(inc, msg, arm, cut)
                        except ValueError as exc:
                            if "Message length" not in str(exc):
                                raise
                            ok = False
                elif "_" in m:
                    family = m.split("_")[0]
                    source_arcs = arcs(geoms[h])
                    bits = width(source_arcs)
                    cells, levels = numeric_grid(bits, family)
                    symbol = min(
                        len(levels) - 1,
                        bisect_right(cells, ratio(canonical(geoms[h]))) - 1,
                    )
                    msg = format(symbol, f"0{bits}b")
                    ok = (
                        width(observed) == bits
                        and decode(cells, symbol, source_arcs) is None
                    )
                    if ok:
                        cut = w / (tag + "_" + family + ".json")
                        if not cut.exists():
                            if decode(cells, int(msg, 2), observed) is None:
                                shutil.copyfile(inc, cut)
                            else:
                                edit_file(
                                    inc,
                                    cut,
                                    arm,
                                    levels[int(msg, 2)],
                                    absolute=True,
                                    program_bounds=True,
                                )
                elif m == "supplied" and any(
                    abs(s - truth * t) > 3 for s, t in observed
                ):
                    cut = w / (tag + "_native_value.json")
                    edit_file(inc, cut, arm, truth, absolute=True, program_bounds=True)
                if ok:
                    raw = read(cut)
                    qc = ratio(canonical(load_garmentcode(raw)))
                    estimate = qc
                    if m == "supplied":
                        estimate = truth
                    elif m.endswith("message"):
                        cells = (
                            cells
                            if cells is not None
                            else bounds(len(msg), reserve_plain=True)
                        )
                        code = int(msg, 2)
                        estimate = min(cells[code + 1], max(cells[code], qc))
                    first = passes_cut(raw, geoms[h])
                else:
                    first = 0
                for e in edits:
                    second = 0
                    if ok:
                        factor = 1.1 if e == "plus10" else goal(estimate, e) / qc
                        key = (cut, factor)
                        if key not in cache:
                            nxt = w / f"{tag}_next{len(cache)}.json"
                            if e == "plus10":
                                continue_edit(cut, arm, nxt)
                            else:
                                edit_file(cut, nxt, arm, factor)
                                new, _ = redistribute(
                                    read(nxt),
                                    "protect_short",
                                    piecewise=True,
                                    prior=raw,
                                )
                                nxt.write_text(json.dumps(new))
                            cache[key] = read(nxt)
                        second = passes_cut(cache[key], ref[h, e])
                    yield {
                        "rank": n,
                        "history": h,
                        "receipt": receipt,
                        "method": m,
                        "request": e,
                        "supported": int(ok),
                        "kept": int(ok and cut.read_bytes() == inc.read_bytes()),
                        "bits": len(msg) if msg else "",
                        "saturated": int(e == "double_excess" and truth >= 1.1),
                        "repair": first,
                        "edit": second,
                        "joint": first * second,
                    }


def run(a):
    reg = a.study / "registration.json"
    meta = read(reg)
    cases = meta["cases"]
    if not (
        meta["start_after"] in (2167, 2467)
        and 0 < len(cases) <= 12
        or a.equal_rates
        and 0 < len(cases) <= 24
        and meta["start_after"] in (229, 983, 1567)
    ):
        raise ValueError("Expected new registered edit-family block")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cases": digest(reg),
            "equal_rates": a.equal_rates,
            "code": digest(Path(__file__)),
            "handoff": digest(Path(__file__).with_name("adaptive_sleeve_handoff.py")),
            "primary": "all four history/receipt combinations pass repair and all three distinct requests, reopening the same cut independently",
        },
    )
    sig = digest(a.out / "protocol.json")
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                r = list(score(c, n, a.dataset, Path(td), a.equal_rates))
            record_json(dest, {"protocol": sig, "rows": r})
        rec = read(dest)
        if len(rec["rows"]) != (72 if a.equal_rates else 48) or rec["protocol"] != sig:
            raise ValueError("Wrong edit-family cache")
        rows.extend(rec["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--equal-rates",
        action="store_true",
        help="Compare midpoint and endpoint codes with the same bit count, guard and edit executor",
    )
    run(p.parse_args())
