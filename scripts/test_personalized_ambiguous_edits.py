"""Recover unilateral gather histories when the author also changed an untransmitted sleeve length."""

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from bound_ambiguous_native_histories import placed_separation
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import fit_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES, ratio, score, transition
from test_published_single_gather_edits import atomic_table


def settings(config, state, length):
    design = deepcopy(config)
    active = state.removeprefix("edit_")
    for side, branch in zip(SIDES, (design["left"], design), strict=True):
        slot = branch["sleeve"]["connect_ruffle"]
        hi = slot["range"][1]
        q = min(1.5, 1 + 0.75 * (hi - 1)) if active in (side, "both") else 1.0
        slot["v"] = (
            min(hi, q + 0.05) if state.startswith("edit_") and active == side else q
        )
    leaf = design["left"]["sleeve"]["length"]
    if length is None:
        del leaf["v"]
    else:
        leaf["v"] = length
    return design


def designs(gid, folder, config, length):
    return {
        k: draft_design(gid, folder, settings(config, k, length))
        for k in ("plain", "both", "left", "right", "edit_left", "edit_right")
    }


def truth(gid, folder):
    config = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
    slot = config["left"]["sleeve"]["length"]
    v = slot["v"]
    lo, hi = slot["range"]
    private = v + (0.08 if v < (lo + hi) / 2 else -0.08) * (hi - lo)
    return {
        "edition": scipy.__version__,
        "private": private,
        "cuts": designs(gid, folder, config, private),
    }


def inverse(gid, folder, receipt):
    config = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
    nominal = config["left"]["sleeve"]["length"]["v"]
    lib = designs(gid, folder, config, nominal)
    state = min(
        ("plain", "both"), key=lambda k: np.linalg.norm(ratio(receipt) - ratio(lib[k]))
    )
    value, diag = fit_length(
        receipt,
        settings(config, state, None),
        folder / (folder.name + "_body_measurements.yaml"),
        gid,
    )
    result = {
        "edition": scipy.__version__,
        "state": state,
        "nominal": nominal,
        "inferred": value,
        "probes": diag["drafts"],
        "public": lib,
        "fitted": None,
        "residual": None,
    }
    if value is not None:
        fitted = designs(gid, folder, config, value)
        result.update(fitted=fitted, residual=placed_separation(fitted[state], receipt))
    return result


def child(args, overlay):
    subprocess.run(
        [sys.executable, __file__, *map(str, args)],
        env={
            **os.environ,
            "PYTHONPATH": str(overlay) + os.pathsep + os.environ["PYTHONPATH"],
        },
        check=True,
    )


def run(a):
    plan = a.cohort / "protocol.json"
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed source")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "rank": a.rank,
            "code": digest(Path(__file__)),
            "source": "older edition only; private left length offset 8% of its allowed range toward farther endpoint",
            "receiver": "sees only damaged native receipt, side choice, and public nominal template. Fit length separately in both editions with the existing inverse; choose edition by lowest initial placed residual on receipt alone",
            "tasks": "opposite hidden sides, both identical damage endpoints; same physical grade as paired handoffs",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    rows = []
    with TemporaryDirectory(dir=a.out) as tmp:
        root = Path(tmp)
        t = root / "truth.json"
        child(("truth", gid, folder, t), a.overlay)
        ref = read(t)
        if ref["edition"] != "1.14.1":
            raise ValueError("Wrong hidden edition")
        for state in ("plain", "both"):
            receipt = ref["cuts"][state]
            f = root / "receipt.json"
            f.write_text(json.dumps(receipt))
            cur = inverse(gid, folder, receipt)
            dest = root / "oldfit.json"
            child(("inverse", gid, folder, f, dest), a.overlay)
            old = read(dest)
            if (cur["edition"], old["edition"]) != ("1.15.3", "1.14.1"):
                raise ValueError("Wrong editions")
            fits = [v for v in (cur, old) if v["residual"] is not None]
            best = min(fits, key=lambda v: v["residual"]) if fits else None
            for side in SIDES:
                future = "edit_" + side
                for method, receiver in (
                    ("nominal_current", cur),
                    ("nominal_source", old),
                    ("relative_current", cur),
                    ("fit_current", cur),
                    ("fit_source", old),
                    ("fit_select", best),
                ):
                    cut = edited = None
                    msg = "ok"
                    if receiver is None:
                        msg = "no_compatible_fit"
                    elif method.startswith("nominal"):
                        cut, edited = (
                            receiver["public"][side],
                            receiver["public"][future],
                        )
                    elif method == "relative_current":
                        lib = receiver["public"]
                        try:
                            cut = transition(
                                receipt,
                                lib[receiver["state"]],
                                lib[side],
                                "both",
                                "mounted",
                            )
                            edited = transition(
                                cut, lib[side], lib[future], side, "mounted"
                            )
                        except (ValueError, KeyError) as ex:
                            msg = str(ex)
                    elif receiver["fitted"] is not None:
                        cut, edited = (
                            receiver["fitted"][side],
                            receiver["fitted"][future],
                        )
                    else:
                        msg = "length_unavailable"
                    rp, _, r = score(cut, ref["cuts"][side])
                    ep, _, e = score(edited, ref["cuts"][future])
                    rows.append(
                        {
                            "rank": a.rank,
                            "receipt": state,
                            "side": side,
                            "method": method,
                            "status": msg,
                            "selected_edition": receiver["edition"]
                            if receiver
                            else None,
                            "receipt_fit_mm": receiver["residual"]
                            if receiver and method.startswith("fit")
                            else None,
                            "length_abs_error": abs(
                                receiver["inferred"] - ref["private"]
                            )
                            if receiver
                            and receiver["inferred"] is not None
                            and method.startswith("fit")
                            else None,
                            "repair_flat": rp,
                            "edit_flat": ep,
                            "repair_placed_mm": r,
                            "edit_placed_mm": e,
                            "joint": int(
                                bool(
                                    rp
                                    and ep
                                    and r is not None
                                    and e is not None
                                    and max(r, e) <= 3
                                )
                            ),
                        }
                    )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for k in ("truth", "inverse"):
        t = sub.add_parser(k)
        t.add_argument("gid")
        t.add_argument("folder", type=Path)
        if k == "inverse":
            t.add_argument("receipt", type=Path)
        t.add_argument("dest", type=Path)
    t = sub.add_parser("trial")
    for k in ("data", "cohort", "overlay", "out"):
        t.add_argument(k, type=Path)
    t.add_argument("--rank", type=int, default=1)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        a.dest.write_text(
            json.dumps(
                truth(a.gid, a.folder)
                if a.action == "truth"
                else inverse(a.gid, a.folder, read(a.receipt))
            )
        )
