"""Separate full redrafting drift from a four-sleeve-panel substitution on the same released designs."""

import argparse
import csv
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize
from test_external_sleeve_length_handoffs import NAMES
from test_paired_release_grading import same_panel, score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def sleeve_geometry(source, donor, names=NAMES):
    """Move only the selected local sleeve boundary shapes; retain all assembly and placement metadata."""
    src, other = (load_garmentcode(x) for x in (source, donor))

    def incident(pattern):
        return Counter(
            tuple(sorted((s.a, s.b)))
            for s in pattern.stitches
            if s.a[0] in NAMES or s.b[0] in NAMES
        )

    if incident(src) != incident(other) or any(
        k not in other.panels
        or k not in src.panels
        or not same_panel(src.panels[k], other.panels[k])
        for k in NAMES
    ):
        return None
    if source.get("properties", {}) != donor.get("properties", {}):
        raise ValueError("Different coordinate conventions")
    result = deepcopy(source)
    for k in names:
        panel = result["pattern"]["panels"][k]
        other_panel = donor["pattern"]["panels"][k]
        panel["vertices"] = deepcopy(other_panel["vertices"])
        for edge, replacement in zip(panel["edges"], other_panel["edges"], strict=True):
            edge.pop("curvature", None)
            if "curvature" in replacement:
                edge["curvature"] = deepcopy(replacement["curvature"])
    return result


def grade(rows, n, h, variant, stage, doc, ref):
    report = (
        {"status": "unavailable", "full": 0}
        if doc is None or ref is None
        else score(doc, load_garmentcode(ref))
    )
    rows.append({"rank": n, "history": h, "variant": variant, "stage": stage, **report})
    return report["full"]


def run(a):
    proto = read(a.frozen / "protocol.json")
    if digest(a.study / "registration.json") != proto["source"]:
        raise ValueError("Roster changed")
    lookup = {
        (r["rank"], r["history"], r["condition"]): r for r in proto["cases"].values()
    }
    with (a.frozen / "ease_scores.csv").open() as f:
        model = {
            (int(r["rank"]), r["history"]): r
            for r in csv.DictReader(f)
            if r["method"] == "model_upper" and r["condition"] == "intact"
        }
    with (a.frozen / "source_model_archive.csv").open() as f:
        archives = {
            (int(r["rank"]), r["history"]): r
            for r in csv.DictReader(f)
            if r["method"] == "archive_model" and r["condition"] == "substituted"
        }
    a.out.mkdir(parents=True, exist_ok=True)
    for n, h, c, _ in roster(a):
        dest = a.out / f"{n:02}_{h}.csv"
        if dest.exists():
            continue
        f = a.dataset.joinpath(*c["gid"].split("__"))
        src = f / (f.name + "_specification.json")
        receipt = lookup[n, h, "substituted"]
        if (
            digest(src) != c["spec"]
            or digest(Path(receipt["receipt"])) != receipt["paper_digest"]
            or digest(f / (f.name + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Changed source or receipt")
        source = read(src)
        donor = read(Path(receipt["receipt"]))
        null = native_spec(c["gid"], f, None)
        future = (
            native_spec(c["gid"], f, min(1.2, c["truth"] + 0.05))
            if h == "gather"
            else source
        )
        local = sleeve_geometry(source, donor)
        local_future = sleeve_geometry(source, future) if h == "gather" else source
        p = model[n, h]
        symbol = p["emitted_symbol"]
        flag = p["selected"] == "1"
        if p["selected"] not in ("", "0", "1") or (symbol and not p["selected"]):
            raise ValueError("Invalid source packet")
        arm = (
            10
            * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        rows = []

        grade(rows, n, h, "whole_no_change", "input", null, source)
        grade(
            rows,
            n,
            h,
            "sleeves_no_change",
            "input",
            sleeve_geometry(source, null),
            source,
        )
        for v, inc, tgt in (("whole", donor, future), ("sleeves", local, local_future)):
            grade(rows, n, h, v, "input", inc, source)
            with TemporaryDirectory(dir=a.out) as td:
                root = Path(td)
                cut = edit = None
                if inc is not None and symbol:
                    path = root / "incoming.json"
                    path.write_text(json.dumps(inc))
                    repair(path, symbol, arm, root / "repair.json", consistent=False)
                    emphasize(root / "repair.json", arm, root / "edit.json", flag)
                    cut, edit = (read(root / x) for x in ("repair.json", "edit.json"))
                rp = grade(rows, n, h, v, "repair", cut, source)
                ep = grade(rows, n, h, v, "edit", edit, tgt)
                if v == "whole" and (rp, ep) != tuple(
                    int(archives[n, h][k]) for k in ("repair", "edit")
                ):
                    raise ValueError(f"Prior score differs for {n} {h}")
        with TemporaryDirectory(dir=a.out) as td:
            tmp = Path(td) / "complete.csv"
            save(tmp, rows)
            tmp.replace(dest)
    rows = []
    for n, h, c, _ in roster(a):
        with (a.out / f"{n:02}_{h}.csv").open() as f:
            rows.extend(csv.DictReader(f))
    save(a.out / "all.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
