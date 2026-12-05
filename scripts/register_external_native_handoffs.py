"""Enroll official test designs outside every generator manifest for native handoff replication."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_equal_length_cap_histories import front


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    previous = read(a.development / "protocol.json")
    if previous["official_split"] != digest(a.split):
        raise ValueError("Changed official split")
    plan = {
        "kind": "first-six-external-native-handoffs-v1",
        "source": digest(a.split),
        "previous": digest(a.development / "protocol.json"),
        "manifests": previous["manifests"],
        "config_limit": 256,
        "target_count": 6,
        "code": digest(Path(__file__)),
        "ordering": "sha256(external-native-handoff-v1/ + full official path); default body, independent left sleeve and two active gathers, connected cubic sleeve fronts and both backs",
        "exclusion": "all generator train, validation and test design IDs; official training and validation design IDs; no repair or edit scores used",
        "method_files": {
            s: digest(Path(__file__).with_name(s))
            for s in (
                "test_released_redraft_handoff.py",
                "test_native_panel_archive.py",
                "test_checked_panel_archive.py",
                "test_native_draft_selector.py",
            )
        },
    }
    start = 0
    if a.after:
        prior = read(a.after / "protocol.json")
        first = read(a.after / "selection.json")
        if (
            prior["selection"] != digest(a.after / "selection.json")
            or first["kind"] not in (plan["kind"], "next-six-external-arc-edits-v1")
            or first["source"] != plan["source"]
            or first["manifests"] != plan["manifests"]
            or len(prior["roster"]) != first["target_count"]
        ):
            raise ValueError("Unmatched first prospectively selected cohort")
        start = first.get("skip", 0) + prior["counts"]["configs"]
        plan.update(
            kind="next-six-external-arc-edits-v1",
            after=digest(a.after / "protocol.json"),
            skip=start,
            endpoint="two direct edition edits; bidirectional arc, index, keep and verified-parent; historical agreement only",
        )
        plan["method_files"]["test_subdivision_sleeve_edits.py"] = digest(
            Path(__file__).with_name("test_subdivision_sleeve_edits.py")
        )
    record_json(a.out / "selection.json", plan)
    if (a.out / "protocol.json").exists():
        if read(a.out / "protocol.json")["selection"] != digest(
            a.out / "selection.json"
        ):
            raise ValueError("Changed prospective selection")
        return
    blocked = set()
    for key, expected in previous["manifests"].items():
        sha = hashlib.sha256()
        with (a.freeze / f"sft.{key}.jsonl").open("rb") as f:
            for line in f:
                sha.update(line)
                blocked.add(json.loads(line)["garment_id"].split("__")[-1])
        if sha.hexdigest() != expected:
            raise ValueError("Changed generator manifest")
    official = read(a.split)
    blocked.update(
        s.split("/")[-1] for k in ("training", "validation") for s in official[k]
    )
    candidates = sorted(
        {
            s
            for s in official["test"]
            if s.split("/")[-2] == "default_body" and s.split("/")[-1] not in blocked
        },
        key=lambda s: hashlib.sha256(
            ("external-native-handoff-v1/" + s).encode()
        ).digest(),
    )
    if a.after and (
        len(candidates) != prior["remaining_candidates"]
        or candidates[start - 1].replace("/", "__") != prior["roster"][-1]["gid"]
    ):
        raise ValueError("Original candidate order changed")
    counts = Counter()
    roster = []
    for name in candidates[start : start + plan["config_limit"]]:
        folder = a.data / name
        path = folder / (folder.name + "_design_params.yaml")
        counts["configs"] += 1
        design = load_yaml(path)["design"]
        if not design["left"]["enable_asym"]["v"] or not all(
            x["sleeve"]["connect_ruffle"]["v"] > 1 for x in (design, design["left"])
        ):
            continue
        spec_path = folder / (folder.name + "_specification.json")
        spec = read(spec_path)
        counts["papers"] += 1
        if not all(
            f"{side}_sleeve_{half}" in spec["pattern"]["panels"]
            for side in ("left", "right")
            for half in ("f", "b")
        ):
            continue
        try:
            for side in ("left", "right"):
                front(spec, side)
        except (KeyError, ValueError):
            continue
        roster.append(
            {
                "gid": name.replace("/", "__"),
                "mask": "11",
                "design": digest(path),
                "spec": digest(spec_path),
            }
        )
        if len(roster) == plan["target_count"]:
            break
    record_json(
        a.out / "protocol.json",
        {
            "external_native": plan["kind"],
            "selection": digest(a.out / "selection.json"),
            "official_split": plan["source"],
            "remaining_candidates": len(candidates),
            "counts": dict(counts),
            "roster": roster,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "split", "freeze", "development", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--after", type=Path)
    run(p.parse_args())
