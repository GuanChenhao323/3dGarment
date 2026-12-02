"""Test whether an independent tape interval can veto an incompatible model declaration."""

import argparse
import csv
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from edit_matched_cap_intents import read
from resolve_plain_sleeve_reach import table
from sleeve_query_geometry import rounded
from test_open_sleeve_intents import BLOCKS
from test_transverse_sleeve_tape import released_task
from transfer_sleeve_width_covariance import fit, infer, records


def estimate(item, cal):
    lo, hi = item["low"], item["high"]
    y = np.array(
        [rounded(x, 5) if np.isfinite(x) else np.nan for x in item["geo_surface"]]
    )
    q = infer(lo, hi, y, cal, "diagonal")
    if q is None:
        return None, None
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(y)
    scale = (lo[ok] + hi[ok]) / 2
    var = np.diag(cal[1])[ok] * scale**2 + 25.0 / 12
    info = np.sum((hi[ok] - lo[ok]) ** 2 / var)
    return q, 0.2 / math.sqrt(info)


def calibrator(data, exclude):
    bank = {key: v for key, v in data.items() if key[0] in BLOCKS and key[0] != exclude}
    errors = []
    for block in sorted({k[0] for k in bank}):
        cal = fit([v for (b, _), v in bank.items() if b != block])
        for (b, _), d in bank.items():
            if b != block:
                continue
            q, scale = estimate(d, cal)
            if q is not None:
                errors.append(abs(q - d["truth"]) / scale)
    if not errors:
        raise ValueError("No calibration residuals")
    index = min(len(errors), math.ceil(0.9 * (len(errors) + 1))) - 1
    return fit(bank.values()), sorted(errors)[index], len(errors)


def run(a):
    data = records(a.reports)
    prior = {
        (x["block"], int(x["rank"])): x
        for x in table(a.reports / "cap_width_covariance_transfer.csv")
        if x["rule"] == "diagonal"
    }
    model = defaultdict(list)
    for r in table(a.scores):
        if r["source"] != "model":
            raise ValueError("Expected model inference")
        if r["method"] == "width_constrained":
            model[r["block"], int(r["rank"])].append(r)
    cases = read(a.study / "protocol.json")["cases"]
    cached = lru_cache(None)(lambda block: calibrator(data, block))
    rows = []
    for key, views in model.items():
        if (
            set(x["view"] for x in views) != {"archived", "received", "redraft"}
            or len(views) != 3
        ):
            raise ValueError("Incomplete three-view pairing")
        block, rank = key
        d = data[key]
        gid = cases[f"{block}_{rank}"]["gid"]
        cal, gamma, n = cached(block if block in BLOCKS else None)
        q, scale = estimate(d, cal)
        radius = gamma * scale if q is not None else None
        frozen = float(prior[key]["choice"]) if prior[key]["choice"] else None
        if (q is None) != (frozen is None) or (
            q is not None and abs(q - frozen) > 1e-9
        ):
            raise ValueError("Frozen diagonal estimate changed")
        with TemporaryDirectory(dir=a.study) as td:
            _, _, grade = released_task(
                gid,
                a.dataset.joinpath(*gid.split("__")),
                d["truth"],
                Path(td),
                program_bounds=True,
            )
            if grade(q) != (int(prior[key]["repair"]), int(prior[key]["edit"])):
                raise ValueError("Frozen diagonal execution changed")
            for r in views:
                bound = (float(r["lo"]), float(r["hi"])) if r["lo"] else None
                revised = q
                if q is not None and bound:
                    revised = float(np.clip(q, *bound))
                conflict = bool(q is not None and bound and abs(revised - q) > radius)
                choices = {
                    "diagonal": q,
                    "always_constrain": revised,
                    "tape_veto": q if conflict else revised,
                }
                original = float(r["choice"]) if r["choice"] else None
                if grade(original) != (int(r["repair"]), int(r["edit"])):
                    raise ValueError("Original model constraint execution changed")
                for policy, v in choices.items():
                    rep, edit = grade(v)
                    rows.append(
                        dict(
                            block=block,
                            rank=rank,
                            view=r["view"],
                            policy=policy,
                            truth=d["truth"],
                            calibration_n=n,
                            gamma=gamma,
                            radius=radius,
                            lo=r["lo"],
                            hi=r["hi"],
                            conflict=int(conflict),
                            choice=v,
                            repair=rep,
                            edit=edit,
                            joint=rep * edit,
                        )
                    )
    if not rows:
        raise ValueError("Empty comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "reports", "study", "scores", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
