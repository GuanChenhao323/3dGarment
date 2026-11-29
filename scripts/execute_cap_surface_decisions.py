"""Execute both design histories using actions selected from global and local surfaces."""

import argparse
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from test_sleeve_span_edits import trial


def choose(row):
    a, b = (row.get(k) for k in ("keep", "repair"))
    if a is None or b is None or a == b:
        return None
    return int(a < b)


def run(a):
    editor = "guarded_chain" if a.chain else "guarded"
    views = read(a.images / "summary.json")
    placement = read(a.decisions)
    if (
        placement["cohort"] != digest(a.cohort / "summary.json")
        or placement["placement"] != read(a.edits / "protocol.json")["decisions"]
        or read(a.global_scores / "protocol.json")["images"]
        != digest(a.images / "summary.json")
        or read(a.local / "protocol.json")["global_control"]
        != digest(a.global_scores / "protocol.json")
    ):
        raise ValueError("Incompatible observations, CAD or decisions")
    signed, manifests = {}, {}
    for name, folder, score_file, metric in a.view_score:
        if (
            name in {"global", "25", "50", "100", "oracle", "logistic", "distance"}
            or name in signed
        ):
            raise ValueError("Repeated method name")
        folder, score_file = Path(folder), Path(score_file)
        images = read(folder / "summary.json")
        scores = read(score_file)
        if (
            scores["images"] != digest(folder / "summary.json")
            or set(images) != set(views)
            or set(scores["cases"]) != set(views)
        ):
            raise ValueError("Changed view or query cohort")
        for gid in views:
            if {k: v["mesh"] for k, v in images[gid]["renders"].items()} != {
                k: v["mesh"] for k, v in views[gid]["renders"].items()
            }:
                raise ValueError("View does not contain the registered meshes")
        signed[name] = (scores["cases"], metric)
        manifests[name] = [digest(score_file), metric]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "geometry": digest(Path(__file__).with_name("test_sleeve_span_edits.py")),
            "anchor": digest(Path(__file__).with_name("anchor_cap_repairs.py")),
            "global": digest(a.global_scores / "summary.json"),
            "local": digest(a.local / "protocol.json"),
            "edits": digest(a.edits / "paired_tasks.json"),
            "decisions": digest(a.decisions),
            "view_scores": manifests,
            "editor": editor,
        },
    )
    counts = Counter()
    for gid in views:
        file = gid.split("__")[-1] + ".json"
        output = a.out / file
        if not output.exists():
            local = read(a.local / file)
            whole = read(a.global_scores / file)
            if local["id"] != gid or whole["id"] != gid:
                raise ValueError("Surface geometry from another garment")
            pairs = list(product((0, 1), repeat=2))
            scores = trial(
                read(a.cohort / file),
                read(a.edits / file),
                placement["rows"][gid]["decisions"],
                a.dataset,
                {f"pair{x}{y}": [x, y] for x, y in pairs},
                chain=a.chain,
            )
            selected = {}
            for method in ("global", "25", "50", "100", *signed):
                choices = {}
                for i, j in pairs:
                    actions = []
                    for kind in ("gather", "plain"):
                        key = f"{kind}{i}_vs_{j}"
                        if method in signed:
                            data, metric = signed[method]
                            observation = data[gid].get(key)
                            v = None if observation is None else observation[metric]
                            actions.append(
                                None
                                if v is None or not isfinite(v) or v == 0
                                else int(v > 0)
                            )
                            continue
                        if method == "global":
                            costs = whole["distances_mm"].get(key, {})
                        else:
                            costs = {
                                arm: v["cost_mm"]
                                for arm, v in local["scores"]
                                .get(key, {})
                                .get(method, {})
                                .items()
                            }
                        actions.append(choose(costs))
                    passed = (
                        None not in actions
                        and scores[f"pair{actions[0]}{actions[1]}/{editor}"]["joint"]
                        == 1
                    )
                    choices[f"{i}/{j}"] = {"actions": actions, "joint": passed}
                selected[method] = choices
            record_json(
                output,
                {
                    "id": gid,
                    "selected": selected,
                    "binary_actions": {
                        f"{x}{y}": scores[f"pair{x}{y}/{editor}"] for x, y in pairs
                    },
                    "controls": {
                        name: scores[name + "/" + editor]
                        for name in ("oracle", "logistic", "distance")
                    },
                },
            )
        case = read(output)
        if case["id"] != gid:
            raise ValueError("Saved case differs")
        for key, rows in case["selected"].items():
            counts[key] += all(v["joint"] for v in rows.values())
        for key, row in case["controls"].items():
            counts[key] += row["joint"]
    record_json(
        a.out / "summary.json",
        {"garments": len(views), "all_repeats_joint": dict(counts)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chain", action="store_true")
    p.add_argument(
        "--view-score",
        action="append",
        nargs=4,
        metavar=("NAME", "FOLDER", "SCORES", "METRIC"),
        default=[],
    )
    for key in (
        "images",
        "global-scores",
        "local",
        "cohort",
        "edits",
        "decisions",
        "dataset",
        "out",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
