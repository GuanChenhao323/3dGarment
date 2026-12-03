"""Does one extra bit from the original underarm improve an otherwise identical received sleeve?"""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from adaptive_sleeve_handoff import continue_edit, pack
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import right_front
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode

POLICIES = ("original", "always_floor", "floor_bit", "residue3", "rounded_mm")


def evidence(method, measurement, lo, hi):
    # The two intervals supplied below are in mm on the source right-front sleeve.
    if method == "always_floor":
        return (50.0, 50.5), 0, 1
    if measurement is None:
        return None, 0, 0
    if method == "floor_bit":
        floor = measurement < 50.5
        return ((50.0, 50.5) if floor else (max(50.5, lo), max(50.5, hi))), 1, 1
    if method == "rounded_mm":
        m = math.floor(measurement + 0.5)
        if not 50 <= m <= 1023:
            return None, 0, 0
        return (max(50.0, m - 0.5), m + 0.5), 10, 1
    if method != "residue3":
        raise ValueError("Unknown reach message")
    # Source sends only this residue, at two millimetres per rounding step.
    residue = math.floor(measurement / 2 + 0.5) % 8
    candidates = [
        (max(50.0, lo, 2 * k - 1), min(hi, 2 * k + 1))
        for k in range(math.ceil((lo - 1) / 2), math.floor((hi + 1) / 2) + 1)
        if k % 8 == residue
    ]
    return (candidates[0] if len(candidates) == 1 else None), 3, len(candidates)


def case(c, n, dat, baseline, w):
    gid = c["gid"]
    folder = dat.joinpath(*gid.split("__"))
    stem = folder.name
    if any(
        digest(folder / (stem + ext)) != c[k]
        for ext, k in (
            ("_design_params.yaml", "design"),
            ("_specification.json", "spec"),
        )
    ):
        raise ValueError("Different source")
    arm = (
        10
        * yaml.safe_load((folder / (stem + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    docs = {
        h: native_spec(gid, folder, q)
        for h, q in (("plain", 1.0), ("gather", c["truth"]))
    }
    geometries = {h: load_garmentcode(doc) for h, doc in docs.items()}
    paths = {}
    for h, doc in docs.items():
        path = w / (h + ".json")
        path.write_text(json.dumps(doc))
        paths[h] = path
    for h, src in paths.items():
        # A width or source rejection is already recorded in the full pipeline baseline.
        if all(int(baseline[h, v]["supported"]) for v in docs):
            msg = pack(src)
        else:
            if any(int(baseline[h, v]["supported"]) for v in docs):
                raise ValueError("Inspect mixed support separately")
            msg = None
        eligible = msg is not None and int(msg, 2) == 0
        dim = right_front(geometries[h], arm) if eligible else None
        measurement = None if dim is None else dim[0]
        for receipt, inc in paths.items():
            ref = baseline[h, receipt]
            seen = (int(ref["repair"]), int(ref["edit"]))
            eligible_edit = eligible and not int(ref["kept"])
            lo = hi = None
            cached = {}
            if eligible_edit:
                cut = w / f"{h}_{receipt}_baseline.json"
                detail = edit_file(
                    inc, cut, arm, 1.0, absolute=True, program_bounds=True
                )
                interval = detail.get("right_sleeve_f", {}).get("interval_mm")
                if interval:
                    lo, hi = interval
            active = lo is not None and hi - lo > 6
            if active:
                mult = 1 if h == "plain" else c["truth"]
                future = load_garmentcode(native_spec(gid, folder, 1.1 * mult))
                original = w / f"{h}_{receipt}_original.json"
                continue_edit(cut, arm, original)
                if (
                    passes_cut(read(cut), geometries[h]),
                    passes_cut(read(original), future),
                ) != seen:
                    raise ValueError("Baseline did not replay")
            for method in POLICIES:
                e = None
                choices = None
                stored = (
                    int(eligible and measurement is not None)
                    * {
                        "original": 0,
                        "always_floor": 0,
                        "floor_bit": 1,
                        "residue3": 3,
                        "rounded_mm": 10,
                    }[method]
                )
                grade = seen
                if active and method != "original":
                    e, _, choices = evidence(method, measurement, lo, hi)
                    if e is not None and e not in cached:
                        fixed = w / f"{h}_{receipt}_cut{len(cached)}.json"
                        nextcut = w / f"{h}_{receipt}_next{len(cached)}.json"
                        edit_file(
                            inc,
                            fixed,
                            arm,
                            1.0,
                            absolute=True,
                            program_bounds=True,
                            plain_reach_range_mm=e,
                            project_evidence=True,
                        )
                        continue_edit(fixed, arm, nextcut)
                        cached[e] = (
                            passes_cut(read(fixed), geometries[h]),
                            passes_cut(read(nextcut), future),
                        )
                    if e is not None:
                        grade = cached[e]
                yield {
                    "rank": n,
                    "history": h,
                    "receipt": receipt,
                    "policy": method,
                    "extra_stored_bits": stored,
                    "triggered": int(active),
                    "interval_lo": lo,
                    "interval_hi": hi,
                    "source_reach_mm": measurement,
                    "choices": choices,
                    "applied": int(e is not None),
                    "repair": grade[0],
                    "edit": grade[1],
                    "joint": grade[0] * grade[1],
                }


def run(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    with a.replay.open(newline="") as f:
        r = [
            x
            for x in csv.DictReader(f)
            if x["consistent"] == "1" and x["protected"] == "1"
        ]
    if len(r) != 4 * len(cases):
        raise ValueError("Incomplete integrated baseline")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cases": digest(reg),
            "reference": digest(a.replay),
            "code": digest(Path(__file__)),
            "trigger_mm": 6,
        },
    )
    sig = digest(a.out / "protocol.json")
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            base = {(v["history"], v["receipt"]): v for v in r if int(v["rank"]) == n}
            with TemporaryDirectory(dir=a.out) as td:
                result = list(case(c, n, a.dataset, base, Path(td)))
            record_json(dest, {"protocol": sig, "rows": result})
        record = read(dest)
        if record["protocol"] != sig or len(record["rows"]) != 4 * len(POLICIES):
            raise ValueError("Changed study")
        rows.extend(record["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "replay", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
