"""Replay the sealed selectors against the original independent 8B grades."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import choose_drawing as model
from experiments.structure import evaluate_walk as base

STUDY = "grade_choose_drawing"
SPEC = model.SPEC
GRADE = "dd93ce05d4bb731802c860f1f2d99e24201ead1b08198b071bb43750bfd6a57a"
PATHS = "5d9c40d6066205c8a20dcfb0b02fb6d031442c4817a103c89a622a4015100f86"
POLICIES = ("lookup", "mixed")
METRICS = ("complete", "t2", "strict", "verified", "joint", "iou_ppm", "f1_ppm")
FIELDS = ("generation_rejected", "relation_rejected", "solver_failed", *METRICS)


def join(r, g, u):
    if r["input"] != g["input"] or model.select(r["values"]) != r["choices"]:
        raise ValueError("Wrong drawing")
    cols = {}
    for arm, k in enumerate(model.ARMS):
        v = r["values"][arm]
        for policy in sorted({x[arm] for x in model.POLICIES.values()}):
            name = k + "_" + policy
            z = g["results"][name]
            if int(v is None) != z["generation_rejected"]:
                raise ValueError("Rejection mismatch")
            if v is not None:
                s = v[policy]
                if int(s is None) != z["solver_failed"] + z["relation_rejected"]:
                    raise ValueError("Execution mismatch")
                if s is not None and (s["bad"], s["n"]) != (z["own_bad"], z["n_pred"]):
                    raise ValueError("Different requests")
            if z["joint"] != z["own"] * z["verified"] * z["full_rule"]:
                raise ValueError("Joint mismatch")
            cols[name] = {f: z[f] for f in FIELDS}
    for f, path in u["path"].items():
        if [
            cols[x][f]
            for x in ("geometry_procedure", "program_procedure", "program_emitted")
        ] != [path[i] for i in (0, 2, 3)]:
            raise ValueError("Changed archive")
    a, b = u["path"]["verified"][::3]
    return {
        "scores": cols,
        "choice": r["choices"],
        "panels": [x["panels"] if x else 0 for x in r["values"]],
        "unseen": u["unseen"],
        "discord": int(a != b),
        "union": int(bool(a or b)),
    }


def cell(r, k, m):
    j = r["choice"][m]
    return {
        "program": j,
        "panels": r["panels"][j],
        **r["scores"][model.ARMS[j] + "_" + model.POLICIES[k][j]],
    }


def tables(rows):
    totals = []
    for group in ("all", "unseen", "discord"):
        seq = [r for r in rows if group == "all" or r[group]]
        for k in POLICIES:
            for m in model.NAMES:
                data = [cell(r, k, m) for r in seq]
                sums = {
                    f: sum(t[f] for t in data) for f in ("program", "panels", *FIELDS)
                }
                for f in ("iou_ppm", "f1_ppm"):
                    sums[f] = round(sums[f] / len(seq))
                totals.append(
                    {
                        "subset": group,
                        "execute": k,
                        "selector": m,
                        "n": len(seq),
                        **sums,
                    }
                )
    diff = []
    for m in model.NAMES:
        for mode, ctrl in [
            ("lookup", m),
            *(
                ("mixed", n)
                for n in ("lookup", "equal", "geometry", "program", "mixed")
                if n != m
            ),
        ]:
            pairs = [(cell(r, "mixed", m), cell(r, mode, ctrl)) for r in rows]
            d = np.array(
                [
                    [
                        (a[f] - b[f]) / (1e6 if f.endswith("_ppm") else 1)
                        for f in METRICS
                    ]
                    for a, b in pairs
                ]
            )
            cp = interval(d)
            for j, f in enumerate(METRICS):
                mean, lo, hi = cp[j]
                diff.append(
                    {
                        "selector": m,
                        "execute": "mixed",
                        "control": ctrl,
                        "control_execute": mode,
                        "metric": f,
                        "n": len(rows),
                        "switch": sum(a["program"] != b["program"] for a, b in pairs),
                        "up": int(sum(d[:, j] > 0)),
                        "down": int(sum(d[:, j] < 0)),
                        "ppm": mean,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return {"choose_drawing.csv": totals, "choose_drawing_changes.csv": diff}


def validate(rows, reports):
    if [sum(r[k] for r in rows) for k in ("unseen", "discord", "union")] != [
        111,
        30,
        91,
    ]:
        raise ValueError("Wrong population")
    t = {
        r["selector"]: r
        for r in reports["choose_drawing.csv"]
        if r["subset"] == "all" and r["execute"] == "mixed"
    }
    if [t[k]["verified"] for k in model.ARMS] != [76, 76]:
        raise ValueError("Fixed choices changed")
    for k in model.ARMS:
        if t[k]["program"] != 500 * model.ARMS.index(k):
            raise ValueError("Wrong choice")


PRED = "9ba810b3235e4714e08d93158f90e4b085a1d256d8fe20b4a3bdd21a7522631f"


def run(root, grade, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    src = root / model.STUDY
    paths = root / "verification_paths"
    archives = []
    for d, t in ((src, PRED), (grade, GRADE), (paths, PATHS)):
        h = locked(d / "all/done.json", t)
        if h["source"] != digest(d / "protocol.json"):
            raise ValueError("Changed parent")
        archives.append((d, h["files"]))
    parent = read(src / "protocol.json")
    if parent["spec"] != digest(SPEC) or parent["code"] != digest(Path(model.__file__)):
        raise ValueError("Different selector")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prediction": PRED,
        "grade": GRADE,
        "paths": PATHS,
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            args = [checked(d, tab, i) for d, tab in archives]
            if any(v["rank"] != i for v in args):
                raise ValueError("Changed rank")
            obj = {"rank": i, "source": digest(out / "protocol.json"), **join(*args)}
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different grade")
            files[f.name] = digest(f)
            rows.append(obj)
        reports = tables(rows) if part == "all" else {}
        if reports:
            validate(rows, reports)
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "grade"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
