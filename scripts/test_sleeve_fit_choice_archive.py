"""Spend two source bits on reproducible sleeve fits or on finer fullness on equalized receipts."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from archived_sleeve_ratio import bounds
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from pygarment.garmentcode import operators
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import pack_class
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode

# Fractions of the pristine torso opening length. The start and end tangents
# orient the change to the corresponding cubic handle.
OFFSETS = ((0.0, 0.0), (-0.02, -0.02), (0.02, 0.02), (-0.02, 0.02))


@contextmanager
def initialize(which):
    original = operators.minimize

    def minimize(fun, x0, *rest, **kwargs):
        if which and fun is operators._bend_extend_2_tangent:
            if np.any(x0) or kwargs.get("method") != "L-BFGS-B":
                raise ValueError("Unexpected native sleeve solver")
            _, length, _, first, last, _ = kwargs["args"]
            a, b = OFFSETS[which]
            x0 = np.array(
                [
                    a * length * first.real,
                    a * length * first.imag,
                    -b * length * last.real,
                    -b * length * last.imag,
                    0.0,
                ]
            )
        return original(fun, x0, *rest, **kwargs)

    operators.minimize = minimize
    try:
        yield
    finally:
        operators.minimize = original


def trial(n, c, a, work):
    gid = c["gid"]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    actual = folder / (sid + "_specification.json")
    if (
        digest(actual) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Registered design changed")
    ref = load_garmentcode(read(actual))
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    msg = pack_class(actual, True)
    cell = int(msg, 2)
    edges = bounds(len(msg), reserve_plain=True)
    lo, hi = edges[cell : cell + 2]
    midpoint = (lo + hi) / 2
    quarters = [lo + (i + 0.5) * (hi - lo) / 4 for i in range(4)]
    measured = ratio(canonical(ref))
    inc = work / "incoming.json"
    record_json(inc, native_spec(gid, folder, 1.0))
    cut = work / "repaired.json"
    action = repair(inc, msg, arm, cut, consistent=False)
    target = load_garmentcode(native_spec(gid, folder, min(1.2, c["truth"] + 0.05)))
    cached = {}

    def build(q, mode):
        if (q, mode) not in cached:
            with initialize(mode):
                cached[q, mode] = native_spec(gid, folder, q)
        return cached[q, mode]

    candidates = {}

    def source(q, i):
        if (q, i) not in candidates:
            candidates[q, i] = score(build(q, i), ref)
        return candidates[q, i]

    def selection(params):
        def cost(j):
            r = source(*params[j])
            return (
                1 - r["full"],
                r["status"] != "scored",
                max(r["sleeve_mm"], r["other_mm"], r["cap_mm"])
                if r["status"] == "scored"
                else float("inf"),
                j,
            )

        return min(range(len(params)), key=cost)

    qmenu = [(q, 0) for q in quarters]
    fits = [(midpoint, i) for i in range(4)]
    nearest = min(range(4), key=lambda j: abs(quarters[j] - measured))
    for policy, menu, choice in (
        ("base_midpoint", [(midpoint, 0)], 0),
        *((f"fixed_fit_{i}", [fits[i]], 0) for i in range(1, 4)),
        *((f"fixed_quarter_{i}", [qmenu[i]], 0) for i in range(4)),
        ("ratio_nearest", qmenu, nearest),
        ("ratio_by_shape", qmenu, selection(qmenu)),
        ("fit_by_shape", fits, selection(fits)),
    ):
        suffix = "" if len(menu) == 1 else format(choice, "02b")
        message = msg + suffix
        decoded = int(message[len(msg) :], 2) if suffix else 0
        q, mode = menu[decoded]
        drafted = source(q, mode)
        received = score(read(inc), ref) if action["action_q"] is None else drafted
        # This diagnostic uses the current native reference for the later edit.
        edited = score(build(min(1.2, q + 0.05), mode), target)
        yield {
            "rank": n,
            "policy": policy,
            "bits": len(message),
            "message": message,
            "decoded_q": q,
            "fit": mode,
            "repair_triggered": int(action["action_q"] is not None),
            "draft_status": drafted["status"],
            "draft_pass": drafted["full"],
            "draft_sleeve_mm": drafted["sleeve_mm"],
            "draft_cap_mm": drafted["cap_mm"],
            "repair": received["full"],
            "edit": edited["full"],
            "joint": received["full"] * edited["full"],
        }


def run(a):
    reg = a.study / "registration.json"
    r = read(reg)
    if r["start_after"] != 2699 or len(r["cases"]) != 41:
        raise ValueError("Use the registered release roster")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": digest(reg),
            "code": digest(Path(__file__)),
            "offsets": list(map(list, OFFSETS)),
            "primary": "source repair and subsequent edit on the equalized receipt of an authored gathered sleeve",
            "selection": "minimum source failure, then minimum worst error, then lowest index; two extra bits",
        },
    )
    sig = digest(a.out / "protocol.json")
    rows = []
    for n, c in enumerate(r["cases"], 1):
        if n > a.count:
            break
        p = a.out / f"rank{n}.json"
        if not p.exists():
            with TemporaryDirectory(dir=a.out) as td:
                result = list(trial(n, c, a, Path(td)))
            record_json(p, {"protocol": sig, "rows": result})
        result = read(p)
        if result["protocol"] != sig or len(result["rows"]) != 11:
            raise ValueError("Invalid rank")
        rows.extend(result["rows"])
    save(a.out / f"scores{a.count}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--count", type=int, choices=[4, 41], default=41)
    run(p.parse_args())
