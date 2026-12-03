"""Localize SciPy sensitivity by exchanging only sleeve tangent-fit optimizer responses between versions."""

import argparse
import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from diagnose_graded_stitch_segmentation import trial
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from pygarment.garmentcode import operators
from scipy.optimize import OptimizeResult
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def objective_inputs(x0, args):
    values = []
    for a in (x0, *args):
        arr = np.asarray(a, dtype=complex).reshape(-1)
        values.extend(np.column_stack((arr.real, arr.imag)).reshape(-1).tolist())
    return values


def run(a):
    reg = a.paired / "registration.json"
    cases = read(reg)["cases"]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(reg),
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "ranks": a.ranks,
            "donor": digest(a.replay / "protocol.json") if a.replay else None,
            "absolute_input_tolerance": 1e-8,
        },
    )
    held = operators.minimize
    results = []
    for rank in a.ranks:
        c = cases[rank - 1]
        gid = c["gid"]
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        src = folder / (sid + "_specification.json")
        if (
            digest(src) != c["spec"]
            or digest(folder / (sid + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Registered target changed")
        target = load_garmentcode(read(src))
        path = f"calls{rank}.json"
        donor = read(a.replay / path) if a.replay else None
        calls = []

        def wrapped(fun, x0, *pos, donor=donor, calls=calls, **kw):
            frame = inspect.currentframe().f_back
            if not (
                frame.f_code.co_name == "curve_match_tangents"
                and frame.f_back.f_globals.get("__name__")
                == "assets.garment_programs.sleeves"
            ):
                return held(fun, x0, *pos, **kw)
            assert (
                not pos
                and fun.__name__ == "_bend_extend_2_tangent"
                and kw["method"] == "L-BFGS-B"
            )
            inputs = objective_inputs(x0, kw["args"])
            previous = (
                donor[len(calls)]
                if donor is not None and len(calls) < len(donor)
                else None
            )
            delta = (
                max(abs(x - y) for x, y in zip(inputs, previous["inputs"], strict=True))
                if previous
                else None
            )
            use = delta is not None and delta <= 1e-8
            if use:
                out = OptimizeResult(
                    x=np.array(previous["response"]), success=previous["success"]
                )
            else:
                out = held(fun, x0, **kw)
            calls.append(
                {
                    "inputs": inputs,
                    "response": out.x.tolist(),
                    "success": bool(out.success),
                    "used": use,
                    "delta": delta,
                }
            )
            return out

        with patch.object(operators, "minimize", wrapped):
            candidate = native_spec(gid, folder, c["truth"])
        if not calls or (donor is not None and len(calls) != len(donor)):
            raise ValueError("Unexpected sleeve tangent optimizer call count")
        record_json(a.out / path, calls)
        results.append(
            dict(
                rank=rank,
                scipy=scipy.__version__,
                calls=len(calls),
                donor_used=sum(x["used"] for x in calls),
                optimizer_success=sum(x["success"] for x in calls),
                max_input_difference=max(
                    (x["delta"] for x in calls if x["delta"] is not None), default=None
                ),
                **trial(load_garmentcode(candidate), target),
            )
        )
    save(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--ranks", type=int, nargs="+", required=True)
    p.add_argument("--replay", type=Path)
    run(p.parse_args())
