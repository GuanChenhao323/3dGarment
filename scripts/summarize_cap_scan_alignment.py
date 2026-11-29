"""Replay scan action choices against the four previously executed CAD outcomes."""

import argparse
from itertools import product
from math import dist, isfinite
from pathlib import Path
from statistics import median

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read


def choice(cost):
    keep, repair = (cost.get(k) for k in ("keep", "repair"))
    if any(x is None or not isfinite(x) for x in (keep, repair)) or keep == repair:
        return None
    return int(keep < repair)


def run(a):
    protocol = read(a.scan / "protocol.json")
    poses = protocol["translations_mm"]
    if (
        protocol["control"] != digest(a.local / "summary.json")
        or read(a.cad / "protocol.json")["local"] != digest(a.cad_local / "protocol.json")
        or read(a.cad_local / "protocol.json")["images"] != protocol["images"]
    ):
        raise ValueError("Scan and executed decisions require the same local control")
    files = {f.name for f in a.scan.glob("rand_*.json")}
    if any(files != {f.name for f in d.glob("rand_*.json")} for d in (a.cad, a.local)):
        raise ValueError("Different garment rosters")
    if len(files) != read(a.scan / "summary.json")["garments"]:
        raise ValueError("Incomplete scan roster")
    results = {}
    for name in sorted(files):
        scan, cad = (read(d / name) for d in (a.scan, a.cad))
        if scan["id"] != cad["id"]:
            raise ValueError("Different garment identities")
        registered = read(a.cad_local / name)
        if registered["id"] != scan["id"]:
            raise ValueError("Different control identities")
        for key, recorded in registered["scores"].items():
            expected = {k: v["cost_mm"] for k, v in recorded.get("50", {}).items()}
            raw = scan["scores"].get(key, {}).get("aligned", {}).get("raw", {})
            if set(raw) != set(expected) or any(abs(raw[k] - v) > 1e-9 for k, v in expected.items()):
                raise ValueError("CAD and scan use different nominal costs")
        result = results[scan["id"]] = {}
        for pose, offset in poses.items():
            row = result[pose] = {}
            for method in ("raw", "fitted"):
                passed, correct, residuals = [], 0, []
                for i, j in product((0, 1), repeat=2):
                    actions = []
                    for kind in ("gather", "plain"):
                        record = scan["scores"].get(f"{kind}{i}_vs_{j}", {}).get(pose, {})
                        action = choice(record.get(method, {}))
                        actions.append(action)
                        correct += action == int(kind == "gather")
                        fit = record.get("correction_mm")
                        if method == "fitted" and fit is not None:
                            residuals.append(dist(fit, [-x for x in offset]))
                    joint = None not in actions and bool(
                        cad["binary_actions"]["".join(map(str, actions))]["joint"]
                    )
                    passed.append(joint)
                    if pose == "aligned" and method == "raw":
                        control = cad["selected"]["50"][f"{i}/{j}"]
                        if control != {"actions": actions, "joint": joint}:
                            raise ValueError("Nominal CAD decision did not replay")
                row[method] = {"joint": all(passed), "correct": correct, "residuals_mm": residuals}
    summary = {}
    for group, subset in [(p, [p]) for p in poses] + [
        ("shifted", [p for p in poses if p != "aligned"])
    ]:
        row = summary[group] = {}
        for method in ("raw", "fitted"):
            by_garment = [[case[p][method] for p in subset] for case in results.values()]
            rows = [r for garment in by_garment for r in garment]
            row[method] = {
                "correct": sum(r["correct"] for r in rows),
                "joint": sum(all(r["joint"] for r in garment) for garment in by_garment),
            }
            values = [x for r in rows for x in r["residuals_mm"]]
            if values:
                row[method]["median_residual_mm"] = median(values)
    record_json(a.out, {"source": digest(Path(__file__)), "scan": digest(a.scan / "summary.json"),
                        "cad": digest(a.cad / "summary.json"), "counts": summary, "cases": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scan", "local", "cad", "cad-local", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
