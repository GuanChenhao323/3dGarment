"""Compare the first compatible gathered and plain unilateral mirror repairs in full cold assembly."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from audit_sleeve_floor_information import ordered
from diagnose_native_gather_drape import simulation_settings
from drape_published_floor_repair import score_cold_paths
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from repair_mirrored_sleeve_sides import mirror, select_side
from semantic_sleeve_edit import emphasize
from sleeve_source_seam_measurements import calibrated_class
from summarize_complete_published_frozen import read as csvrows
from test_one_sided_sleeve_intent import combine, side_evidence
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_source_relative_sleeve_substitution import relative
from trace_sleeve_decisions_to_edits import save

from sewable.core.pattern import load_garmentcode

METHODS = (
    "source",
    "unchanged",
    "received_ruler",
    "query_when_split",
    "source_model_bit",
)


def run(a):
    proto = read(a.frozen / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed enrollment")
    scores = csvrows(a.scores)
    ranks = {
        int(r["rank"])
        for r in scores
        if r["history"] == a.history and r["damage"] == "left" and r["available"] == "1"
    }
    n = min(ranks)
    cases = [c for rank, h, c, _ in roster(a) if rank == n and h == a.history]
    (c,) = cases
    f = a.dataset.joinpath(*c["gid"].split("__"))
    sid = f.name
    spec = f / (sid + "_specification.json")
    source = read(spec)
    meas = f / (sid + "_body_measurements.yaml")
    simroot = Path(read(a.system / "system.json")["bodies_default_path"])
    standard = a.system / simroot / "mean_all.yaml"
    basebody = load_yaml(standard)["body"]
    body = load_yaml(meas)["body"]
    control = read(a.control / "protocol.json")
    a.sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    if (
        digest(spec) != c["spec"]
        or digest(f / (sid + "_design_params.yaml")) != c["design"]
        or f.parent.name != "default_body"
        or digest(a.body) != control["body"]
        or digest(a.sim) != control["simulator"]
        or digest(a.body) != digest(a.system / simroot / "mean_all.obj")
        or any(
            body[k] != basebody[k]
            for k in ("height", "waist", "wrist", "arm_pose_angle", "arm_length")
        )
    ):
        raise ValueError("Different source paper, native collider or system")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = load_yaml(a.control / "release_config.yaml")
    cfg["sim"]["config"] = simulation_settings(
        f.parent / "dataset_properties_default_body.yaml"
    )
    a.config = a.out / "release_config.yaml"
    if not a.config.exists():
        with a.config.open("x") as stream:
            yaml.safe_dump(cfg, stream)
    if load_yaml(a.config) != cfg:
        raise ValueError("Simulation settings changed")
    a.resolution = cfg["sim"]["config"]["resolution_scale"]
    arm = 10 * body["arm_length"]
    (record,) = [
        r
        for r in proto["cases"].values()
        if r["rank"] == n
        and r["history"] == a.history
        and r["condition"] == "substituted"
    ]
    donor = Path(record["receipt"])
    if digest(donor) != record["paper_digest"]:
        raise ValueError("Changed receipt")
    base = native_spec(c["gid"], f, None)
    inc = combine(relative(source, base, read(donor)), source)
    labels, _, whole = side_evidence(inc)
    ruler = calibrated_class(load_garmentcode(source), 0.1)
    prior = {
        r["method"]: r
        for r in scores
        if int(r["rank"]) == n and r["history"] == a.history and r["damage"] == "left"
    }
    (model_row,) = [
        r
        for r in csvrows(a.frozen / "ease_scores.csv")
        if int(r["rank"]) == n
        and r["history"] == a.history
        and r["condition"] == "intact"
        and r["method"] == "model_upper"
    ]
    model = {"0": False, "1": True}[model_row["selected"]]
    target = (
        relative(source, base, native_spec(c["gid"], f, min(1.2, c["truth"] + 0.05)))
        if a.history == "gather"
        else source
    )
    files = {}
    paths = {}
    flat = []
    for m in METHODS:
        if m == "source":
            docs = (source, target)
        elif m == "unchanged":
            docs = (inc, inc)
        else:
            flag = (
                whole
                if m == "received_ruler"
                else model
                if m == "source_model_bit"
                else ruler
                if labels["left"] != labels["right"]
                else whole
            )
            choice = "average" if m == "received_ruler" else select_side(labels, flag)
            cut = mirror(inc, choice)
            if int(flag) != int(prior[m]["selected"]) or cut is None:
                raise ValueError("Different mirror action")
            edited = cut
            if flag:
                with TemporaryDirectory(dir=a.out) as td:
                    raw, out = Path(td) / "cut.json", Path(td) / "edited.json"
                    raw.write_text(json.dumps(cut))
                    emphasize(raw, arm, out, flag)
                    edited = read(out)
            docs = (cut, edited)
        for stage, doc, truth in zip(
            ("repair", "edit"), docs, (source, target), strict=True
        ):
            g = score(doc, load_garmentcode(truth))
            if m != "source" and g["full"] != int(prior[m][stage]):
                raise ValueError(
                    "Unilateral flat score differs from registered execution"
                )
            d = deepcopy(doc)
            pat = d["pattern"]
            order = [k for k in pat["panel_order"] if k is not None]
            if set(order) != set(pat["panels"]) or len(order) != len(set(order)):
                raise ValueError("Invalid native panel order")
            pat["panel_order"] = order
            d.setdefault("parameters", {})
            d.setdefault("parameter_order", [])
            key = hashlib.sha256(
                json.dumps(ordered(d), sort_keys=True).encode()
            ).hexdigest()
            if key not in files:
                path = a.out / stage / m / spec.name
                path.parent.mkdir(exist_ok=True, parents=True)
                registered_spec(path, d, create=True)
                files[key] = path
            paths[stage, m] = files[key]
            flat.append(
                dict(history=a.history, rank=n, step=stage, method=m, cut_hash=key, **g)
            )
    save(a.out / "flat.csv", flat)
    record_json(
        a.out / "protocol.json",
        {
            "registry": proto["source"],
            "frozen": digest(a.frozen / "protocol.json"),
            "rank": n,
            "history": a.history,
            "source_scores": digest(a.scores),
            "eligible": sorted(ranks),
            "side": "left",
            "body": digest(a.body),
            "body_measurements": digest(meas),
            "config": digest(a.config),
            "simulator": digest(a.sim),
            "study_script": digest(Path(__file__)),
            "cuts": {s + "_" + m: digest(p) for (s, m), p in paths.items()},
        },
    )
    if not a.prepare_only:
        score_cold_paths(a, arm, paths, METHODS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "dataset",
        "study",
        "frozen",
        "scores",
        "control",
        "body",
        "system",
        "texture",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--history", required=True, choices=("plain", "gather"))
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
