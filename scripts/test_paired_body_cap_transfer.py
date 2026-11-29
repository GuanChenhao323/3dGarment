"""Redraft the same design on its released second body and replay the frozen sleeve tasks."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from compare_visible_repairs import pair
from edit_matched_cap_intents import trial as edit_trial
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import alignment, program_twins
from probe_program_cap_ambiguity import canonical, declared
from render_cap_action_queries import read
from replay_native_gather_edits import topology
from test_sleeve_span_edits import trial as span_trial
from transfer_sleeve_witnesses import cap_edges


def decisions(gather, damaged, model, cut):
    v = np.array([alignment(canonical(x)) for x in (gather, damaged)])
    logits = ((v - model["center"]) / model["scale"]) @ model["weights"] + model["bias"]
    return {
        "logistic": (logits > 0).astype(int).tolist(),
        "distance": (np.linalg.norm(v, axis=1) <= cut).astype(int).tolist(),
    }


def check_twins(plain, pg, gather, gg, damaged):
    if topology(plain) != topology(gather):
        return "changed topology"
    if canonical(gather, False) != canonical(damaged, False):
        return "different flat observations"
    lengths = oriented_lengths(canonical(gather))
    orig = oriented_lengths(canonical(plain))
    joints = list(cap_edges(canonical(gather)).values())
    if len({pair(*k) for k in joints}) != 4:
        return "changed sleeve interface"
    for k in joints:
        decl = declared(gather, gg, k)
        if (
            declared(plain, pg, k)[:1] != ["seam_equal"]
            or decl[:3] != ["gather", list(k[0]), list(k[1])]
            or abs(decl[3] - 1.2) > 1e-4
        ):
            return "changed native relation"
        t, b = lengths[k]
        if (
            orig[k][1] != b
            or abs(orig[k][0] - b) > 3
            or abs(t / 1.2 - b) > 3
            or abs(t - b) <= 3
        ):
            return "native lengths do not implement both histories"
    return None


def trial(a, gid, model, cut, old_decisions):
    batch, body, sid = gid.split("__")
    if body != "default_body":
        raise ValueError("Expected a paired default-to-random intervention")
    control = read(a.cohort / (sid + ".json"))
    cad = read(a.cad / (sid + ".json"))
    if control["id"] != gid or cad["id"] != gid:
        raise ValueError("Different default-body donor")
    folders = [a.dataset / batch / k / sid for k in (body, "random_body")]
    params = [p / (sid + "_design_params.yaml") for p in folders]
    measures = [p / (sid + "_body_measurements.yaml") for p in folders]
    if [digest(params[0]), digest(measures[0])] != control["inputs"]:
        raise ValueError("Changed default drafting inputs")
    if not all(p.exists() for p in (params[1], measures[1])):
        return {"id": gid, "excluded": "paired source unavailable"}
    if (
        yaml.safe_load(params[0].read_text())["design"]
        != yaml.safe_load(params[1].read_text())["design"]
    ):
        return {"id": gid, "excluded": "design parameters differ"}
    if digest(measures[1]) == digest(measures[0]):
        return {"id": gid, "excluded": "body measurements identical"}
    models = {}
    for label, params_file, bp in zip(
        ("default_body", "random_body"), params, measures, strict=True
    ):
        row = {
            "id": "__".join((batch, label, sid)),
            "inputs": [digest(params_file), digest(bp)],
            "seed_id": gid,
        }
        twins = program_twins(row, a.dataset, require_exact=False)
        why = check_twins(*twins)
        arm = yaml.safe_load(bp.read_text())["body"]["arm_length"]
        item = models[label] = {"row": row, "arm_length_cm": arm, "excluded": why}
        if why:
            continue
        pred = decisions(twins[2], twins[4], model, cut)
        item["decisions"] = pred
        if label == "default_body":
            if any(pred[n] != old_decisions[n] for n in pred):
                raise ValueError("Original classifier did not replay")
            item["outcomes"] = cad["controls"]
        else:
            baseline = edit_trial(row, model, pred["logistic"], a.dataset)
            if "excluded" in baseline:
                item["excluded"] = baseline["excluded"]
                continue
            outcomes = span_trial(row, baseline, pred, a.dataset, chain=True)
            item["outcomes"] = {
                m: outcomes[m + "/guarded_chain"]
                for m in ("oracle", "logistic", "distance")
            }
    return {"id": gid, "bodies": models}


def run(a):
    ids = read(a.registration)["cases"]
    model = read(a.model)
    thresholds = read(a.rules / "protocol.json")
    past = read(a.decisions)
    if thresholds["training_model"] != digest(a.model) or past["cohort"] != digest(
        a.cohort / "summary.json"
    ):
        raise ValueError("Different placement fit or native cohort")
    if not set(ids).issubset(past["rows"]) or set(ids) & set(model["ids"]):
        raise ValueError("Holdout overlap or missing controls")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "roster": digest(a.registration),
            "model": digest(a.model),
            "decisions": digest(a.decisions),
            "rules": digest(a.rules / "protocol.json"),
            "cad": digest(a.cad / "summary.json"),
            "native": digest(
                Path(__file__).with_name("probe_cap_placement_evidence.py")
            ),
            "editor": digest(Path(__file__).with_name("test_sleeve_span_edits.py")),
            "cohort": digest(a.cohort / "summary.json"),
        },
    )
    allcases = []
    for gid in ids:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(
                f,
                trial(
                    a,
                    gid,
                    model,
                    thresholds["cut_mm"]["distance"],
                    past["rows"][gid]["decisions"],
                ),
            )
        c = read(f)
        if c["id"] != gid:
            raise ValueError("Different saved donor")
        allcases.append(c)
    both = [
        c["bodies"]
        for c in allcases
        if "bodies" in c and all(not v["excluded"] for v in c["bodies"].values())
    ]
    groups = {}
    for b in ("default_body", "random_body"):
        groups[b] = {
            m: {
                "joint": sum(c[b]["outcomes"][m]["joint"] for c in both),
                "intent": sum(
                    (c[b]["decisions"].get(m, [1, 0]) == [1, 0]) for c in both
                ),
            }
            for m in ("oracle", "distance", "logistic")
        }
    record_json(
        a.out / "summary.json",
        {"registered": len(ids), "eligible_both": len(both), "groups": groups},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "registration",
        "cohort",
        "model",
        "rules",
        "decisions",
        "cad",
        "dataset",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
