"""Replay matched receipts and compare plain-space versus requested-edit bisection."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from query_sleeve_calibration import plan, answer_bounds
from resolve_plain_sleeve_reach import bounds_score, table
from sewable.core.pattern import load_garmentcode
from test_adaptive_plain_reach import bisect_range


def settings(path, mode):
    if mode == "grid":
        return {
            10: [
                (float(r["length"]), r)
                for r in table(path)
                if r["same"] == "1" and r["bits"] == "1"
            ]
        }
    groups = defaultdict(list)
    metadata = {int(r["rank"]): r for r in table(path / "families.csv")}
    for r in table(path / "actions.csv"):
        if r["policy"] != "bisect_1":
            continue
        rank = int(r["rank"])
        meta = metadata[rank]
        low, high = (float(meta[k]) for k in ("low", "high"))
        k = (low, (low + high) / 2, high)[int(r["setting"])]
        groups[rank].append((k, r))
    return groups


def run(dataset, study, records, output, mode):
    cases = read(study / "registration.json")["cases"]
    result = []
    for rank, items in settings(records, mode).items():
        if not items:
            raise ValueError("Missing identical-receipt controls")
        c = cases[rank - 1]
        gid = c["gid"]
        q = c["truth"]
        folder = dataset.joinpath(*gid.split("__"))
        sid = folder.name
        orig = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]["sleeve"]["length"]["v"]
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )

        def draft(k, f):
            return native_spec(gid, folder, f, length_multiplier=k / orig)

        with TemporaryDirectory(dir=study) as td:
            work = Path(td)
            spec = draft(items[0][0], 1.2)
            source = work / "source.json"
            source.write_text(json.dumps(spec))
            query = plan(spec, arm, q)
            cut_cache = {}
            for k, r in items:
                obs = float(r["plain_mm"])
                target = load_garmentcode(draft(k, q))
                future = load_garmentcode(draft(k, 1.1 * q))
                for policy in ("plain_half", "edit_half"):
                    bounds = code = None
                    if query["ask"]:
                        interval = (query["lower_mm"], query["upper_mm"])
                        if policy == "plain_half":
                            bounds, code = bisect_range(interval, obs, 1)
                        else:
                            code = int(obs > query["threshold_mm"])
                            bounds = answer_bounds(query, code)
                    if bounds not in cut_cache:
                        i = len(cut_cache)
                        cut = work / f"cut_{i}.json"
                        edit = work / f"edit_{i}.json"
                        edit_file(
                            source,
                            cut,
                            arm,
                            q,
                            absolute=True,
                            program_bounds=True,
                            plain_reach_range_mm=bounds,
                        )
                        edit_file(cut, edit, arm, 1.1)
                        cut_cache[bounds] = (read(cut), read(edit))
                    cut, edit = cut_cache[bounds]
                    er, _, _, rep = bounds_score(cut, target)
                    ee, _, _, ed = bounds_score(edit, future)
                    if policy == "plain_half" and (
                        abs(er - float(r["repair_mm"])) > 1e-6
                        or abs(ee - float(r["edit_mm"])) > 1e-6
                    ):
                        raise ValueError("Original bisection failed numerical replay")
                    result.append(
                        dict(
                            rank=rank,
                            length=k,
                            plain_mm=obs,
                            policy=policy,
                            asked=int(query["ask"]),
                            threshold_mm=(
                                sum(interval) / 2
                                if policy == "plain_half"
                                else query["threshold_mm"]
                            )
                            if query["ask"]
                            else None,
                            message=code,
                            repair_mm=er,
                            edit_mm=ee,
                            joint=rep * ed,
                        )
                    )
    if not result:
        raise ValueError("No comparable settings")
    with output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "records", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--mode", choices=("grid", "families"), required=True)
    run(**vars(p.parse_args()))
