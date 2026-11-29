"""Execute repair and fullness edits chosen from target RGB or generator seam types."""

import argparse
from pathlib import Path

import numpy as np

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from score_cap_unknown_camera import errors, observation
from test_sleeve_span_edits import trial


def choose(query, keep, repair):
    if query is None or keep is None or repair is None:
        return [None] * 3
    diff = errors(query, repair) - errors(query, keep)
    return [None if not np.isfinite(v) or v == 0 else int(v > 0) for v in diff]


def emitted_action(ops):
    kinds = [op[0] if op else None for op in ops]
    if kinds == ["gather"] * 4:
        return 1
    if kinds == ["seam_equal"] * 4:
        return 0
    return None


def run(a):
    images = read(a.images / "summary.json")
    view = a.mask_images or a.images
    masks = read(view / "summary.json")
    if set(masks) != set(images):
        raise ValueError("Mask and image rosters differ")
    decisions = read(a.decisions)
    if decisions["cohort"] != digest(a.cohort / "summary.json") or (
        decisions["placement"] != read(a.edits / "protocol.json")["decisions"]
    ):
        raise ValueError("Mismatched placement or CAD references")
    generators = {}
    for folder in a.generator:
        proto = read(folder / "protocol.json")
        doc = read(folder / "results.json")
        if (
            proto["images"] != digest(a.images / "summary.json")
            or proto["cohort"] != decisions["cohort"]
            or doc["registration"] != digest(folder / "protocol.json")
            or set(doc["cases"]) != set(images)
        ):
            raise ValueError("Generator image, cohort or roster differs")
        name = proto["input"]
        if name in generators:
            raise ValueError("Repeated generator layout")
        generators[name] = doc["cases"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "evaluator": digest(Path(__file__).with_name("test_sleeve_span_edits.py")),
            "anchor": digest(Path(__file__).with_name("anchor_cap_repairs.py")),
            "images": digest(a.images / "summary.json"),
            "masks": digest(view / "summary.json"),
            "decisions": digest(a.decisions),
            "edits": digest(a.edits / "paired_tasks.json"),
            "generators": [digest(f / "results.json") for f in a.generator],
            "endpoint": "strict joint native repair and edit on both histories, every query and candidate repeat; mixed generator outputs and ties abstain",
        },
    )
    by_method = {}
    for gid, group in images.items():
        file = gid.split("__")[-1] + ".json"
        dest = a.out / file
        if not dest.exists():
            renders = {}
            for k, m in group["renders"].items():
                saved = masks[gid]["renders"][k]
                if any(saved[n] != m[n] for n in ("image", "mesh", "visible_pixels")):
                    raise ValueError("Mask was rendered from different observations")
                renders[k] = observation(view, gid, k, saved)
            paths = {}
            for i in range(2):
                keys = [kind + str(i) for kind in ("gather", "plain")]
                for j in range(2):
                    choices = [
                        choose(
                            renders.get(k),
                            renders.get("keep" + str(j)),
                            renders.get("repair" + str(j)),
                        )
                        for k in keys
                    ]
                    for index, name in enumerate(
                        ("visible_cloth", "luminance", "gradient")
                    ):
                        paths.setdefault(name, {})[f"{i}/{j}"] = [
                            v[index] for v in choices
                        ]
                for name, rows in generators.items():
                    paths.setdefault(name, {})[str(i)] = [
                        emitted_action(rows[gid][k]["ops"]) for k in keys
                    ]
            pairs = {
                tuple(v)
                for cases in paths.values()
                for v in cases.values()
                if None not in v
            }
            extra = {f"binary{a}{b}": [a, b] for a, b in pairs}
            metrics = trial(
                read(a.cohort / file),
                read(a.edits / file),
                decisions["rows"][gid]["decisions"],
                a.dataset,
                extra,
            )
            results = {}
            for name, cases in paths.items():
                results[name] = {}
                for key, v in cases.items():
                    score = {} if None in v else metrics[f"binary{v[0]}{v[1]}/guarded"]
                    results[name][key] = {"keep_gather_plain": v, "score": score}
            for name in ("logistic", "distance", "oracle"):
                results[name] = {"0": {"score": metrics[name + "/guarded"]}}
            record_json(dest, {"id": gid, "methods": results})
        case = read(dest)
        if case["id"] != gid:
            raise ValueError("Case record has wrong ID")
        for name, rows in case["methods"].items():
            by_method.setdefault(name, []).append(
                all(v["score"].get("joint", 0) for v in rows.values())
            )
    record_json(
        a.out / "summary.json",
        {
            "protocol": digest(a.out / "protocol.json"),
            "garments": len(images),
            "all_repeats_complete": {k: sum(v) for k, v in by_method.items()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "decisions", "cohort", "edits", "dataset", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--generator", nargs="*", type=Path, default=[])
    p.add_argument("--mask-images", type=Path)
    run(p.parse_args())
