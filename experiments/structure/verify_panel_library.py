"""Reconcile slots, independent residual counts and archived whole-panel studies."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read

from experiments.structure import evaluate_walk as base
from experiments.structure import library_motion as motion
from experiments.structure import panel_compatibility as comp
from experiments.structure import panel_library as bank


def load(root, key, mod):
    p = root / key
    base.check(p, "first")
    base.check(p, "all")
    meta = read(p / "protocol.json")
    if meta["code"] != digest(Path(mod.__file__)) or meta.get(
        "spec", meta.get("plan")
    ) != digest(mod.SPEC):
        raise ValueError("Source revision drift")
    files = read(p / "all/done.json")["files"]
    ids = [int(k[5:-5]) for k in files if k.startswith("case_")]
    cases = {i: checked(p, files, i) for i in ids}
    if len(cases) != 84 or sum(int(v["novel"]) for v in cases.values()) != 42:
        raise ValueError("Support drift")
    for name, t in mod.tables(list(cases.values())).items():
        if (
            not render(t)
            == (p / "all" / name).read_bytes()
            == Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift " + name)
    print(key, len(cases), digest(p / "all/done.json"))
    return cases


def run(root):
    private(root)
    x = load(root, "panel_library", bank)
    y = load(root, "panel_compatibility", comp)
    z = load(root, "panel_move", motion)
    if set(x) != set(y) or set(x) != set(z):
        raise ValueError("Unpaired cases")
    for i, row in x.items():
        if row["novel"] != y[i]["novel"] or row["novel"] != z[i]["novel"]:
            raise ValueError("Changed stratum")
        s = row["scores"]
        if len(row["picks"]) != s["predicted"]["panels"]:
            raise ValueError("Missing picks")
        for entry in row["picks"]:
            if not entry["ids"]:
                continue
            ids = entry["ids"]
            a = entry["chosen"]
            ranks = entry["rank"]
            d = entry["distance"]
            if (
                a["nearest"] != ids[0]
                or a["restricted"] not in ids
                or not d["reference_query"] <= d["restricted"] <= d["nearest"]
                or (ranks and a["reference_query"] != ids[ranks - 1])
                or (not ranks and a["reference_query"] in ids)
            ):
                raise ValueError("Inconsistent shortlist")
        for arm in comp.ARMS:
            prior = y[i]["result"][arm]
            m = z[i]["result"][arm]
            for k in ("start", "extended"):
                start = prior["start"] if k == "start" else prior[k]["joint"]
                a = m[k]
                if (
                    int(start <= 3) != a["initial"]
                    or a["motion"] > 10.000001
                    or a["initial"] > a["solved"]
                    or a["solved"] > a["possible"]
                    or a["harm"]
                    or a["independent"] > z[i]["result"]["declared"][k]["possible"]
                    or (
                        arm == "declared"
                        and (
                            a["independent"] != a["solved"]
                            or a["independent_bad"] != a["after"]
                        )
                    )
                ):
                    raise ValueError("Invalid motion or cross-score")
            if m["extended"]["missed"] > prior["extended"]["impossible"]:
                raise ValueError("Relaxation excluded original options")
        if (
            z[i]["result"]["declared"]["start"]["before"]
            != s["predicted"]["supplied_over"]
        ):
            raise ValueError("Declared count drift")
        if y[i]["result"]["declared"]["short"]["joint"] > 3 and any(
            s[k]["supplied_pass"] for k in ("nearest", "restricted")
        ):
            raise ValueError("Lost feasible assignment")
    print("All 84 paired drawing, feasibility and motion records agree")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
