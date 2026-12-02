"""Test the same authored sleeve on intact, equalized and excess receipts."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from compare_sleeve_width_profiles import SITES
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import candidate_geodesics
from sleeve_query_geometry import rounded
from test_open_sleeve_intents import BLOCKS, observation_candidates
from test_transverse_sleeve_tape import observed_lines, passes_cut, resolution
from transfer_sleeve_width_covariance import fit, infer, records
from transfer_sleeve_witnesses import cap_edges


def estimate(receipt, work, folder, arm, y, cal):
    pat = load_garmentcode(read(receipt))
    lengths = [
        (pat.edge(s).length(), pat.edge(t).length())
        for s, t in cap_edges(canonical(pat)).values()
    ]
    if len(lengths) != 4:
        raise ValueError("Expected four cap joins")
    refs = []
    for idx, factor in enumerate((1.0, 1.2)):
        src = receipt
        if max(abs(l - factor * t) for l, t in lengths) > 3.0:
            src = work / f"ref{idx}.json"
            edit_file(receipt, src, arm, factor, absolute=True)
        ref = candidate_geodesics(
            src, work / f"mesh{idx}", folder.name, resolution(folder.parent), SITES
        )
        refs.append(np.array([ref[f] for f in SITES], dtype=float))
    return infer(*refs, y, cal, "diagonal"), lengths


def case_scores(c, rank, folder, cal, reference, root):
    gid, truth = c["gid"], c["truth"]
    sid = folder.name
    release = folder / (sid + "_specification.json")
    if (
        digest(release) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Registered source changed")
    actual = load_garmentcode(read(release))
    edited = load_garmentcode(native_spec(gid, folder, 1.1 * truth))
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    obs = root / "obs"
    obs.mkdir()
    marks = observed_lines(obs, folder, sid, actual, SITES, True)
    y = np.array([rounded(marks[f]["geo_surface"], 5) for f in SITES])
    rows = []
    for label, factor in (
        ("released", None),
        ("native_intact", truth),
        ("equalized", 1.0),
        ("excess", 1.2),
    ):
        work = root / label
        work.mkdir()
        receipt = release
        if factor is not None:
            receipt = work / "received.json"
            receipt.write_text(json.dumps(native_spec(gid, folder, factor)))
        choice, lengths = estimate(receipt, work, folder, arm, y, cal)
        if choice is None:
            raise ValueError("Missing seven-station estimate")

        @lru_cache(None)
        def action(q):
            cut = receipt
            if q is not None:
                cut = work / ("cut_" + q.hex() + ".json")
                edit_file(receipt, cut, arm, q, absolute=True, program_bounds=True)
            out = work / (cut.stem + "_plus10.json")
            edit_file(cut, out, arm, 1.1)
            return passes_cut(read(cut), actual), passes_cut(read(out), edited)

        for policy, q, gate in (
            ("keep", None, False),
            ("equalize", 1.0, True),
            ("diagonal", choice, False),
            ("diagonal_gate", choice, True),
            ("supplied_gate", truth, True),
        ):
            delta = None if q is None else max(abs(l - q * t) for l, t in lengths)
            retain = q is None or (gate and delta <= 3.0)
            repair, edit = action(None if retain else q)
            rows.append(
                dict(
                    rank=rank,
                    receipt=label,
                    policy=policy,
                    truth=truth,
                    choice=q,
                    max_cap_change_mm=delta,
                    kept=int(retain),
                    repair=repair,
                    edit=edit,
                    joint=repair * edit,
                )
            )
        if label == "excess":
            replay = work / "old_replay"
            replay.mkdir()
            refs = observation_candidates(folder, receipt, replay, SITES)
            old = infer(
                *[np.array([d[f] for f in SITES]) for d in refs], y, cal, "diagonal"
            )
            repair, edit = action(None if old == 1.2 else old)
            if abs(float(reference["choice"]) - old) > 1e-8 or (repair, edit) != (
                int(reference["repair"]),
                int(reference["edit"]),
            ):
                raise ValueError("Frozen high-receipt replay failed")
            rows.append(
                dict(
                    rank=rank,
                    receipt=label,
                    policy="frozen_replay",
                    truth=truth,
                    choice=old,
                    max_cap_change_mm=max(abs(l - old * t) for l, t in lengths),
                    kept=int(old == 1.2),
                    repair=repair,
                    edit=edit,
                    joint=repair * edit,
                )
            )
    return rows


def main(a):
    protocol = a.study / "registration.json"
    cases = read(protocol)["cases"]
    reference = {
        int(r["rank"]): r
        for r in csv.DictReader((a.study / "test_scores.csv").read_text().splitlines())
        if r["rule"] == "diagonal"
    }
    cal = fit([v for (b, _), v in records(a.reports).items() if b in BLOCKS])
    a.out.mkdir(exist_ok=True, parents=True)
    version = digest(Path(__file__))
    rows = []
    for i, c in enumerate(cases, 1):
        path = a.out / f"case_{i}.json"
        if not path.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                scores = case_scores(
                    c,
                    i,
                    a.dataset.joinpath(*c["gid"].split("__")),
                    cal,
                    reference[i],
                    Path(tmp),
                )
            record_json(
                path, dict(protocol=digest(protocol), script=version, scores=scores)
            )
        result = read(path)
        if (
            result["protocol"] != digest(protocol)
            or result["script"] != version
            or len(result["scores"]) != 21
        ):
            raise ValueError("Mismatched receipt study")
        rows.extend(result["scores"])
        if a.pilot:
            return
    with (a.out / "scores.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "reports", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    main(p.parse_args())
