"""Test whether visible transverse bending predicts design-specific drape bias."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_sleeve_width_profiles import SITES
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import table
from sleeve_query_geometry import rounded
from test_open_sleeve_intents import BLOCKS, observation_candidates
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import observed_lines, released_task
from transfer_sleeve_width_covariance import fit, infer, records

from sewable.core.pattern import load_garmentcode


def observation(folder, work, pattern):
    marks = observed_lines(work, folder, folder.name, pattern, SITES, True)
    surface, chord = (
        np.array([marks[s][k] for s in SITES], dtype=float)
        for k in ("geo_surface", "geo_chord")
    )
    if not (np.isfinite(surface).all() and np.isfinite(chord).all()):
        return surface, None
    if np.any(chord > surface + 1e-5):
        raise ValueError("Chord exceeds the shortest surface path")
    lengths, spans = (np.array([rounded(v, 5) for v in a]) for a in (surface, chord))
    return surface, float(np.median(1 - spans / lengths))


def mean_at(x, train_x, residual, mean):
    center = train_x.mean()
    delta = train_x - center
    denom = delta @ delta
    if denom < 1e-12:
        return mean
    slope = delta @ (residual - mean) / denom
    return mean + (np.clip(x, train_x.min(), train_x.max()) - center) * slope


def run(a):
    data = sorted(
        (key, item) for key, item in records(a.reports).items() if key[0] in BLOCKS
    )
    cal = fit([d for _, d in data])
    if len(data) != 30 or cal[2] != 30:
        raise ValueError("Different donor population")
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "donor_blocks": sorted(BLOCKS),
        "profiles": [
            digest(a.reports / f"cap_profile_release_{b}.csv") for b in sorted(BLOCKS)
        ],
        "registrations": [
            digest(a.root / (b + "_prior128") / "registration.json")
            for b in sorted(BLOCKS)
        ],
        "tests": [digest(p / "registration.json") for p in a.studies],
        "references": [digest(p / "test_scores.csv") for p in a.studies],
    }
    record_json(a.out / "protocol.json", stamp)
    train_x, offsets = [], []
    for (block, rank), d in data:
        gid = read(a.root / (block + "_prior128") / "registration.json")["cases"][
            rank - 1
        ]
        folder = a.dataset.joinpath(*gid.split("__"))
        checkpoint = a.out / f"donor_{block}_{rank}.json"
        if not checkpoint.exists():
            path = folder / (folder.name + "_specification.json")
            with TemporaryDirectory(dir=a.out) as td:
                raw, x = observation(folder, Path(td), load_garmentcode(read(path)))
            if x is None or not np.allclose(raw, d["geo_surface"], atol=1e-6, rtol=0):
                raise ValueError("Donor observations changed")
            record_json(
                checkpoint, {"code": stamp["code"], "source": digest(path), "x": x}
            )
        result = read(checkpoint)
        if result["code"] != stamp["code"]:
            raise ValueError("Changed donor code")
        train_x.append(result["x"])
        offsets.append(
            (d["geo_surface"] - d["geo_flat"]) / ((d["high"] + d["low"]) / 2)
        )
    xs, ys = np.array(train_x), np.array(offsets)
    if not np.allclose(ys.mean(axis=0), cal[0], rtol=0, atol=1e-12):
        raise ValueError("Different reference mean")
    for idx, study in enumerate(a.studies):
        cases = read(study / "registration.json")["cases"]
        baseline = {
            int(r["rank"]): r
            for r in table(study / "test_scores.csv")
            if r["rule"] == "diagonal"
        }
        if len(cases) != len(baseline):
            raise ValueError("Incomplete baseline")
        rows = []
        for rank, c in enumerate(cases, 1):
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            checkpoint = a.out / f"test_{idx}_{rank}.json"
            if not checkpoint.exists():
                path = folder / (folder.name + "_specification.json")
                if (
                    digest(path) != c["spec"]
                    or digest(folder / (folder.name + "_design_params.yaml"))
                    != c["design"]
                ):
                    raise ValueError("Test source changed")
                with TemporaryDirectory(dir=a.out) as td:
                    work = Path(td)
                    actual, repair, grade = released_task(
                        c["gid"], folder, c["truth"], work, program_bounds=True
                    )
                    raw, x = observation(folder, work, actual)
                    y = np.array(
                        [rounded(v, 5) if np.isfinite(v) else np.nan for v in raw]
                    )
                    lo, hi = (
                        np.array([v[s] for s in SITES], dtype=float)
                        for v in observation_candidates(
                            folder, repair(1.2), work, SITES
                        )
                    )
                    rr = []
                    for rule, arr in (
                        ("diagonal", None),
                        ("bend", xs),
                        ("permuted", np.roll(xs, 1)),
                    ):
                        mu = (
                            cal[0]
                            if arr is None or x is None
                            else mean_at(x, arr, ys, cal[0])
                        )
                        q = infer(lo, hi, y, (mu, *cal[1:]), "diagonal")
                        rep, ed = grade(q)
                        if rule == "diagonal":
                            ref = baseline[rank]
                            correct = (q is None and not ref["choice"]) or (
                                q is not None
                                and ref["choice"]
                                and abs(q - float(ref["choice"])) < 1e-8
                            )
                            if not correct or (rep, ed) != (
                                int(ref["repair"]),
                                int(ref["edit"]),
                            ):
                                raise ValueError("Frozen scores changed")
                        rr.append(
                            {
                                "rank": rank,
                                "rule": rule,
                                "truth": c["truth"],
                                "choice": q,
                                "bend": x,
                                "repair": rep,
                                "edit": ed,
                                "joint": rep * ed,
                            }
                        )
                record_json(checkpoint, {"code": stamp["code"], "rows": rr})
            saved = read(checkpoint)
            if saved["code"] != stamp["code"]:
                raise ValueError("Changed test code")
            rows.extend(saved["rows"])
        save(a.out / f"scores_{idx}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "root", "reports", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("studies", type=Path, nargs="+")
    run(p.parse_args())
