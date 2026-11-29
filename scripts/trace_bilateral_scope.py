"""Link inferred factors to repair and clean-twin outcomes on identical selected seams."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def check_stage(d, c, broken):
    if not broken:
        return "initially_valid"
    if not d or not d["target_pass"]:
        return "unrecovered"
    if d["lost"]:
        return "lost_seams"
    if d["untouched_over_1mm"]:
        return "untouched_geometry"
    if not c or c["lost"] or c["untouched_over_1mm"]:
        return "clean_twin"
    return "joint"


def summarize(a):
    study = json.loads(a.selection.read_text())
    protocol = json.loads((a.run / "protocol.json").read_text())
    if protocol["input"] != hashlib.sha256(a.selection.read_bytes()).hexdigest():
        raise ValueError("Unmatched factor study")
    arms = protocol["arms"]
    traces = []
    checks = 0
    scopes = protocol.get("scopes")

    def arm_factor(arm):
        if not scopes:
            return arm
        scope = next(
            s for s in sorted(scopes, key=len, reverse=True) if arm.startswith(s + "_")
        )
        return arm[len(scope) + 1 :]

    base = "full_original" if scopes else "original"
    for name in protocol["models"]:
        sub = [
            r for r in study["traces"] if r["model"] == name and r["view"] != "clean"
        ]
        for t in sub:
            rid = t["id"]
            v = t["view"]
            file = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
            paths = [f"{view}_{name}_{file}" for view in ("clean", v)]
            c, d = [json.loads((a.run / path).read_text()) for path in paths]
            if (d["id"], d["view"], c["id"], c["view"], d["model"], c["model"]) != (
                rid,
                v,
                rid,
                "clean",
                name,
                name,
            ):
                raise ValueError("Different paired trace")
            if a.baseline:
                for current, path in zip((c, d), paths):
                    old = json.loads((a.baseline / path).read_text())
                    if any(
                        old.get(k) != current.get(k)
                        for k in (
                            "id",
                            "model",
                            "view",
                            "broken",
                            "active",
                            "pristine_pass",
                            "parse_failure",
                        )
                    ):
                        raise ValueError("Different repair input")
                    for arm, metrics in current["arms"].items():
                        oldname = arm[5:] if scopes and arm.startswith("full_") else arm
                        if oldname in old["arms"]:
                            if any(
                                metrics[k] != x for k, x in old["arms"][oldname].items()
                            ):
                                raise ValueError("Original arm changed")
                            checks += 1
            outcomes = {}
            for arm in arms:
                m = d["arms"].get(arm, {})
                ctrl = c["arms"].get(arm, {})
                stage = check_stage(m, ctrl, d["broken"])
                outcomes[arm] = {
                    "factor_ok": t["scores"][arm_factor(arm)],
                    "target_pass": m.get("target_pass", False),
                    "stage": stage,
                    "losses": m.get("lost", 0),
                    "off_target_losses": (
                        m.get("lost", 0) - m.get("lost_touching_target", 0)
                        if "lost_touching_target" in m
                        else None
                    ),
                    "untouched_other_panels": m.get("untouched_other_panels"),
                    "untouched": m.get("untouched_over_1mm"),
                    "clean_ok": bool(
                        ctrl and not ctrl["lost"] and not ctrl["untouched_over_1mm"]
                    ),
                }
            traces.append(
                {
                    "id": rid,
                    "model": name,
                    "view": v,
                    "stratum": t["program_across_sides"],
                    "broken": d["broken"],
                    "active": d.get("active"),
                    "outcomes": outcomes,
                }
            )
    summary = {}
    for m in protocol["models"]:
        for v in ("sparse", "broad"):
            for label in ("all", "different_over_3mm", "same_factor"):
                rows = [
                    r
                    for r in traces
                    if r["model"] == m
                    and r["view"] == v
                    and (label == "all" or r["stratum"] == label)
                ]
                if not rows:
                    continue
                broken = [r for r in rows if r["broken"]]
                stats = {}
                for arm in arms:
                    outcomes = [r["outcomes"][arm] for r in rows]
                    damaged = [r["outcomes"][arm] for r in broken]
                    stages = Counter(q["stage"] for q in damaged)
                    differences = np.array(
                        [
                            int(r["outcomes"][arm]["stage"] == "joint")
                            - int(r["outcomes"][base]["stage"] == "joint")
                            for r in broken
                        ]
                    )
                    ci = None
                    if len(differences):
                        ix = np.random.default_rng(0).integers(
                            len(broken), size=(5000, len(broken))
                        )
                        ci = (
                            100
                            * np.quantile(differences[ix].mean(axis=1), [0.025, 0.975])
                        ).tolist()
                    stats[arm] = {
                        "stage_counts": dict(stages),
                        "initially_valid_target_lost": sum(
                            not r["outcomes"][arm]["target_pass"]
                            for r in rows
                            if not r["broken"]
                        ),
                        "correct_factor": sum(q["factor_ok"] for q in damaged),
                        "correct_and_recovered": sum(
                            q["factor_ok"] and q["target_pass"] for q in damaged
                        ),
                        "wrong_and_recovered": sum(
                            not q["factor_ok"] and q["target_pass"] for q in damaged
                        ),
                        "clean_preserved": sum(q["clean_ok"] for q in outcomes),
                        "lost_seams": sum(q["losses"] for q in outcomes),
                        "off_target_losses": (
                            sum(q["off_target_losses"] for q in outcomes)
                            if all(q["off_target_losses"] is not None for q in outcomes)
                            else None
                        ),
                        "joint_gain": int((differences > 0).sum()),
                        "joint_loss": int((differences < 0).sum()),
                        "joint_difference_ci95_pp": ci,
                    }
                summary["_".join((m, v, label))] = {
                    "n": len(rows),
                    "broken": len(broken),
                    "arms": stats,
                }
    if a.baseline and not checks:
        raise ValueError("No shared controls compared")
    record_json(
        a.out, {"summary": summary, "common_arm_checks": checks, "rows": traces}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("selection", "run", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    summarize(p.parse_args())
