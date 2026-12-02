"""Estimate one fullness from correlated transverse widths using disjoint paired donors."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from edit_matched_cap_intents import read
from resolve_plain_sleeve_reach import table
from sleeve_query_geometry import rounded
from test_open_sleeve_intents import BLOCKS
from test_sewn_hem_reference import HOLDOUT
from test_transverse_sleeve_tape import released_task


def array(text):
    x = np.array([float(x) if x else np.nan for x in text.split("|")])
    if x.shape != (7,):
        raise ValueError("Expected seven stations")
    return x


def records(reports):
    result = {}
    for block in (*BLOCKS, *HOLDOUT):
        for row in table(reports / f"cap_profile_release_{block}.csv"):
            key = (block, int(row["rank"]))
            item = result.setdefault(key, {})
            source = row["source"]
            if row["method"] == "absolute" and row["step"] == "0":
                item[source] = array(row["widths_mm"])
                if source == "geo_flat":
                    item.update(
                        low=array(row["low_mm"]),
                        high=array(row["high_mm"]),
                        truth=float(row["truth"]),
                    )
            if (
                source == "geo_surface"
                and row["step"] == "5"
                and row["method"] in ("both", "absolute")
            ):
                item[row["method"]] = row
    if len(result) != 43:
        raise ValueError("Incomplete roster")
    return result


def fit(rows):
    residuals = []
    for item in rows:
        scale = (item["low"] + item["high"]) / 2
        if np.all(np.isfinite(scale)) and np.all(scale > 0):
            delta = (item["geo_surface"] - item["geo_flat"]) / scale
            if np.all(np.isfinite(delta)):
                residuals.append(delta)
    if len(residuals) < 8:
        raise ValueError(
            "Too few complete paired garments to estimate seven-station covariance"
        )
    data = np.asarray(residuals)
    mean = data.mean(axis=0)
    centered = data - mean
    scatter = centered[:, :, None] * centered[:, None, :]
    sample = scatter.mean(axis=0)
    target = np.eye(len(mean)) * np.trace(sample) / len(mean)
    variance = np.sum((scatter - sample) ** 2) / len(data) ** 2
    distance = np.sum((sample - target) ** 2)
    shrinkage = min(1.0, variance / distance) if distance else 0.0
    return mean, sample + shrinkage * (target - sample), len(data), shrinkage


def infer(low, high, y, calibration, rule):
    mean, cov, _, _ = calibration
    use = np.isfinite(low) & np.isfinite(high) & np.isfinite(y)
    if rule in ("both", "absolute"):
        requested = [1, 3] if rule == "both" else list(range(7))
        if not all(use[requested]):
            return None
        use[:] = False
        use[requested] = True
    if not np.any(use):
        return None
    low, high, y = low[use], high[use], y[use]
    mean = mean[use]
    cov = cov[np.ix_(use, use)]
    scale = (low + high) / 2
    if np.any(scale <= 0):
        raise ValueError("Invalid flat reference width")
    shifted = low.copy()
    if rule in ("mean", "diagonal", "full"):
        shifted += scale * mean
    spread = high - low
    weight = spread
    if rule in ("diagonal", "full", "covariance_only"):
        sigma = scale[:, None] * cov * scale[None, :] + np.eye(len(y)) * 25 / 12
        if rule == "diagonal":
            sigma = np.diag(np.diag(sigma))
        weight = np.linalg.solve(sigma, spread)
    denom = weight @ spread
    if denom < 1e-12:
        return None
    return float(1 + 0.2 * np.clip(weight @ (y - shifted) / denom, 0, 1))


def run(a):
    data = records(a.reports)

    @lru_cache(None)
    def model(block):
        donors = [d for (b, _), d in data.items() if b in BLOCKS and b != block]
        return fit(donors)

    rows = []
    for (block, rank), d in data.items():
        cfg = read(a.root / (block + "_prior128") / "registration.json")
        gid = cfg["cases"][rank - 1]
        folder = a.dataset.joinpath(*gid.split("__"))
        y = np.array(
            [rounded(v, 5) if np.isfinite(v) else np.nan for v in d["geo_surface"]]
        )
        cal = model(block if block in BLOCKS else "heldout")
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            _, _, grade = released_task(
                gid, folder, d["truth"], Path(tmp), program_bounds=True
            )
            for rule in (
                "both",
                "absolute",
                "mean",
                "diagonal",
                "covariance_only",
                "full",
            ):
                v = infer(d["low"], d["high"], y, cal, rule)
                rep, edit = grade(v)
                if rule in ("both", "absolute"):
                    ref = d[rule]
                    match = (
                        np.isclose(v, float(ref["choice"]), rtol=0, atol=1e-9)
                        if ref["choice"] and v is not None
                        else (v is None and not ref["choice"])
                    )
                    if not match or (rep, edit) != (
                        int(ref["repair"]),
                        int(ref["edit"]),
                    ):
                        raise ValueError("Uncorrected comparison changed")
                rows.append(
                    dict(
                        block=block,
                        rank=rank,
                        split="previous_holdout"
                        if block in HOLDOUT
                        else "leave_block_out",
                        rule=rule,
                        donors=cal[2],
                        shrinkage=cal[3],
                        available=int(np.isfinite(y).sum()),
                        truth=d["truth"],
                        choice=v,
                        absolute_error=abs(v - d["truth"]) if v is not None else None,
                        repair=rep,
                        edit=edit,
                        joint=rep * edit,
                    )
                )
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "reports", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
