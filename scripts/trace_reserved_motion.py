"""Identify motion responses without changing the independent evaluator."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from reserve_motion import BRANCHES
from role_capacity import EXEC
from seam_fragments import signature

BOUND = "efd3d87240da55eb889cb966452f814639f2734c7b149545e911bdabe951b954"
SOURCES = {
    "role_capacity": "role_capacity",
    "role_execution": "verify_role_draw",
    "motion_grade": "grade_reserved_motion",
}


def classify(r, z):
    c = r["results"]["program"]
    if (
        any(c[k] != z[s] for k, s in (("full", "full_rule"), ("joint", "joint")))
        or c["executed"] != c["full"] * z["self_pass"]
    ):
        raise ValueError("Different original")
    if not r["complete"]:
        return "incomplete"
    if not c["full"]:
        return "incorrect_open" if r["bound"]["feasible"] else "incorrect_blocked"
    if c["fits"] != c["executed"]:
        raise ValueError("Execution differs from feasibility")
    if c["fits"]:
        return "joint" if c["joint"] else "other"
    sol = r["proof"][c["witness"]]["solution"]
    if sol is None:
        return "no_solution"
    if sol["radius"] <= 10.000001:
        raise ValueError("Witness ignored")
    if sol["radius"] <= 20.000001:
        return "within20"
    if sol["radius"] <= 30.000001:
        return "within30"
    return "above30"


def outcome(x, y):
    if (y["complete"], y["full_rule"]) != (x["complete"], x["full_rule"]):
        raise ValueError("Changed target")
    return {
        "own": y["self_pass"],
        "t2": y["t2"],
        "joint": y["joint"],
        "verified": y["verified"],
        "verification_gain": int(y["verified"] > x["verified"]),
        "verification_loss": int(y["verified"] < x["verified"]),
        "t2_gain": int(y["t2"] > x["t2"]),
        "t2_loss": int(y["t2"] < x["t2"]),
        "cut": y["t1_fail"],
        "over": y["over"],
        "lost": y["lost"],
        "reassigned": y["reassigned"],
        "joint_gain": int(y["joint"] > x["joint"]),
        "joint_loss": int(y["joint"] < x["joint"]),
        "joint_miss_own": int(y["full_rule"] and not y["self_pass"]),
        "joint_miss_reference": int(
            y["full_rule"] and y["self_pass"] and not y["directed"]
        ),
        "joint_miss_cut": int(
            y["full_rule"] and y["self_pass"] and y["directed"] and y["t1_fail"]
        ),
        "joint_miss_rematch": int(
            y["full_rule"]
            and y["self_pass"]
            and y["cut_directed"]
            and not y["stable_cut"]
        ),
        "joint_miss_t2": int(
            y["full_rule"] and y["self_pass"] and y["stable_cut"] and not y["t2"]
        ),
    }


def tables(rows):
    out = []
    for tag in ["all", *sorted({r[0] for r in rows})]:
        group = [z for k, z in rows if tag == "all" or tag == k]
        for s in ("original", *BRANCHES):
            g = [outcome(z["original"], z[s]) for z in group]
            a = {k: sum(x[k] for x in g) for k in g[0]}
            if a["joint"] + sum(
                v for k, v in a.items() if k.startswith("joint_miss")
            ) != sum(z[s]["full_rule"] for z in group):
                raise ValueError("Missing outcomes")
            out.append(dict(group=tag, schedule=s, n=len(g), **a))
    return {"response_groups.csv": out}


def run(root, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    if (
        seals["role_capacity"] != BOUND
        or seals["role_execution"] != EXEC
        or any(
            src[k][0]["inputs"]["role_execution"] != EXEC
            for k in ("role_capacity", "motion_grade")
        )
    ):
        raise ValueError("Different source")
    out = root / "motion_response"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "inputs": seals,
        "helpers": signature(
            (
                *SOURCES.values(),
                "reserve_motion",
                "check_plan_evidence",
                "direct_gather_mode",
            )
        ),
    }
    rows = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        r, g, t = [checked(root / k, v[1], i) for k, v in src.items()]
        z = t["scores"]["program"]
        if (
            z["original"] != g["scores"]["program"]
            or not r["input"]["role_execution"]
            == t["input"]["role_execution"]
            == src["role_execution"][1][name]
        ):
            raise ValueError("Mismatched host")
        rows.append((classify(r, z["original"]), z))
    data = tables(rows)
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        finish(out, "all", {}, data)
    else:
        if inputs(out, "all", Path(__file__).stem)[0] != meta:
            raise ValueError("Changed protocol")
    for k, v in data.items():
        if (
            published
            and not render(v)
            == (Path("reports") / k).read_bytes()
            == (out / "all" / k).read_bytes()
        ):
            raise ValueError("Changed report")
        print(k, digest(out / "all" / k))
        print(
            render(
                [
                    x
                    for x in v
                    if x["group"] in ("other", "within20", "within30", "above30")
                ]
            ).decode()
        )
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
