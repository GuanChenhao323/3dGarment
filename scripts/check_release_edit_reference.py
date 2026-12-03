"""Apply the same three requests to an unmodified published cut and its native regeneration."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from adaptive_sleeve_handoff import continue_edit
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from redistribute_sleeve_cap_segments import redistribute
from test_archived_fullness_requests import goal
from test_shared_sleeve_reach_families import save
from trace_archived_sleeve_continuation import grade
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def trial(c, n, data, work, baseline):
    gid = c["gid"]
    root = data.joinpath(*gid.split("__"))
    stem = root.name
    release = root / (stem + "_specification.json")
    if (
        digest(release) != c["spec"]
        or digest(root / (stem + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Changed registered release")
    q = c["truth"]
    arm = (
        10
        * yaml.safe_load((root / (stem + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    native = work / "native.json"
    native.write_text(json.dumps(native_spec(gid, root, q)))
    targets = {"unchanged": load_garmentcode(read(native))}
    for e in ("plus10", "half_excess", "double_excess"):
        targets[e] = load_garmentcode(native_spec(gid, root, goal(q, e)))
    for origin, cut in [("native", native), ("release", release)]:
        raw = read(cut)
        measured = ratio(canonical(load_garmentcode(raw)))
        cache = {}
        for method, estimate in [("paper", measured), ("supplied", q)]:
            for e, target in targets.items():
                factor = (
                    1
                    if e == "unchanged"
                    else (1.1 if e == "plus10" else goal(estimate, e) / measured)
                )
                key = (e, factor)
                if key not in cache:
                    dest = work / f"{origin}{len(cache)}.json"
                    if e == "unchanged":
                        result = raw
                    elif e == "plus10":
                        continue_edit(cut, arm, dest)
                        result = read(dest)
                    else:
                        edit_file(cut, dest, arm, factor)
                        result, _ = redistribute(
                            read(dest), "protect_short", piecewise=True, prior=raw
                        )
                    cache[key] = grade(result, target)
                out = cache[key]
                if (
                    origin == "native"
                    and e != "unchanged"
                    and out["full"] != int(baseline[n, method, e]["edit"])
                ):
                    raise ValueError("Intact native check disagrees with reference")
                yield dict(
                    rank=n,
                    origin=origin,
                    method=method,
                    request=e,
                    measured=measured,
                    declared=q,
                    **out,
                )


def run(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    with a.scores.open(newline="") as f:
        base = {
            (int(r["rank"]), r["method"], r["request"]): r
            for r in csv.DictReader(f)
            if r["history"] == r["receipt"] == "gather"
            and r["method"] in ("paper", "supplied")
        }
    if len(base) != 6 * len(cases):
        raise ValueError("Incomplete native baseline")
    a.out.mkdir(exist_ok=True, parents=True)
    protocol = a.out / "protocol.json"
    record_json(
        protocol,
        {
            "reg": digest(reg),
            "baseline": digest(a.scores),
            "code": digest(Path(__file__)),
            "reference": "same native program for both origins; true release-edition edited drawing unavailable",
        },
    )
    sig = digest(protocol)
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                r = list(trial(c, n, a.dataset, Path(td), base))
            record_json(dest, {"protocol": sig, "rows": r})
        rec = read(dest)
        if rec["protocol"] != sig or len(rec["rows"]) != 16:
            raise ValueError("Incomplete reference trace")
        rows.extend(rec["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "scores", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
