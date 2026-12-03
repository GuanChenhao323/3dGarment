"""Decompose each frozen seven-width estimate into signed fullness errors on the same paper."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_sleeve_width_profiles import SITES
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import table
from sleeve_candidate_width import candidate_geodesics
from sleeve_query_geometry import rounded
from test_open_sleeve_intents import BLOCKS, observation_candidates
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import observed_lines, released_task, resolution
from transfer_sleeve_width_covariance import fit, infer, records


def trial(c, folder, old, cal, w):
    sid = folder.name
    if (
        digest(folder / (sid + "_specification.json")) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Changed registered source")
    truth = c["truth"]
    actual, repair, grade = released_task(
        c["gid"], folder, truth, w, program_bounds=True
    )
    low, high = (
        np.array([d[s] for s in SITES])
        for d in observation_candidates(folder, repair(1.2), w, SITES)
    )
    marks = observed_lines(w, folder, sid, actual, SITES, True)
    if any(marks[s][k] is None for s in SITES for k in ("geo_surface", "geo_flat")):
        return dict(status="incomplete tracks")
    raw, flat = (
        np.array([marks[s][k] for s in SITES]) for k in ("geo_surface", "geo_flat")
    )
    y = np.array([rounded(v, 5) for v in raw])

    def widths(path, name):
        v = candidate_geodesics(path, w / name, sid, resolution(folder.parent), SITES)
        return np.array([v[s] for s in SITES], dtype=float)

    regenerated = w / "native.json"
    regenerated.write_text(json.dumps(native_spec(c["gid"], folder, truth)))
    geom = widths(repair(truth), "executed_width")
    native = widths(regenerated, "native_width")
    scale = (low + high) / 2
    spread = high - low
    factor = (truth - 1) / 0.2
    linear = low + spread * factor
    offset = scale * cal[0]
    weights = spread / (scale**2 * np.diag(cal[1]) + 25 / 12)
    if weights @ spread <= 1e-12:
        return dict(status="unidentified")
    coeff = 0.2 * weights / (weights @ spread)
    parts = {
        k: float(coeff @ v)
        for k, v in dict(
            interpolation=geom - linear,
            executed_to_native=native - geom,
            native_to_release=flat - native,
            drape_offset=raw - flat - offset,
            rounding=y - raw,
        ).items()
    }
    unbounded = truth + sum(parts.values())
    q = infer(low, high, y, cal, "diagonal")
    if (
        abs(float(old["choice"]) - q) > 1e-8
        or abs(np.clip(unbounded, 1, 1.2) - q) > 1e-8
    ):
        raise ValueError("Error components do not reproduce frozen estimate")
    parts["clipping"] = q - unbounded
    readings = {
        "baseline": y,
        "exact_surface": raw,
        "paired_offset_only": flat + offset + (y - raw),
        "paired_offset_and_exact": flat + offset,
    }
    rows = []
    for mode, z in readings.items():
        value = infer(low, high, z, cal, "diagonal")
        rep, ed = grade(value)
        if mode == "baseline" and (rep, ed) != (int(old["repair"]), int(old["edit"])):
            raise ValueError("Frozen CAD grade failed replay")
        rows.append(
            dict(
                mode=mode,
                truth=truth,
                choice=value,
                repair=rep,
                edit=ed,
                joint=rep * ed,
                **parts,
            )
        )
    return dict(status="complete", rows=rows)


def run(a):
    reg = a.study / "registration.json"
    scores = a.study / "test_scores.csv"
    cases = read(reg)["cases"]
    frozen = {int(r["rank"]): r for r in table(scores) if r["rule"] == "diagonal"}
    cal = fit([d for (b, _), d in records(a.reports).items() if b in BLOCKS])
    if cal[2] != 30 or len(frozen) != len(cases):
        raise ValueError("Different donors or test roster")
    a.out.mkdir(exist_ok=True, parents=True)
    stamp = dict(reg=digest(reg), scores=digest(scores), code=digest(Path(__file__)))
    record_json(a.out / "protocol.json", stamp)
    allrows = []
    coverage = []
    for rank, c in enumerate(cases, 1):
        f = a.out / f"case_{rank}.json"
        if not f.exists():
            with TemporaryDirectory(dir=a.out) as td:
                row = trial(
                    c,
                    a.dataset.joinpath(*c["gid"].split("__")),
                    frozen[rank],
                    cal,
                    Path(td),
                )
            record_json(f, dict(**stamp, **row))
        r = read(f)
        if any(r[k] != v for k, v in stamp.items()):
            raise ValueError("Different decomposition")
        coverage.append(dict(rank=rank, status=r["status"]))
        allrows.extend(dict(rank=rank, **p) for p in r.get("rows", []))
    save(a.out / "coverage.csv", coverage)
    if allrows:
        save(a.out / "scores.csv", allrows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "reports", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
