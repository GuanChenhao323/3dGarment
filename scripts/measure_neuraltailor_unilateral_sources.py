"""Read sleeve cap ratios and sleeve-panel areas from NeuralTailor on the frozen test drapes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from data.panel_classes import PanelClasses
from data.pattern_converter import InvalidPatternDefError, NNSewingPattern
from edit_matched_cap_intents import read
from identify_equal_length_caps_from_surface import cut_area
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_neuraltailor_cap_drapes import WEIGHTS, model, predict
from test_published_single_gather_edits import atomic_table
from sewable.core.pattern import FormatError, load_garmentcode


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    shape, stitch = (model(a.upstream, k) for k in WEIGHTS)
    classes = a.upstream / shape[1]["panel_classification"]
    names = PanelClasses(str(classes))
    roster = read(a.enrollment / "protocol.json")["roster"]
    floor = min(
        float(s.split()[2])
        for s in a.body.read_text().splitlines()
        if s.startswith("v ")
    )
    shift = np.array([0.0, -112.0733 - 100 * floor, 0.0])
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "enrollment": digest(a.enrollment / "protocol.json"),
            "source": digest(Path(__file__)),
            "predict": digest(
                Path(__file__).with_name("test_neuraltailor_cap_drapes.py")
            ),
            "official_checkpoints": WEIGHTS,
            "mapped_stitch_scores": True,
            "panel_classes": digest(classes),
            "body": digest(a.body),
            "translation_cm": shift.tolist(),
        },
    )
    records = []
    for rank, item in enumerate(roster, 1):
        cache = a.out / f"r{rank:03}.json"
        if not cache.exists():
            gid = item["gid"]
            folder = a.data.joinpath(*gid.split("__"))
            mesh = folder / (folder.name + "_sim.ply")
            seed = int.from_bytes(
                hashlib.sha256((gid + "/published").encode()).digest()[:4], "big"
            )
            features, decoded = predict(mesh, seed, shift, shape, stitch, names, True)
            stats = shape[1]["standardize"]
            outlines = (
                features * stats["gt_scale"]["outlines"] + stats["gt_shift"]["outlines"]
            )
            pattern = NNSewingPattern(view_ids=False, panel_classifier=names)
            areas = {}
            try:
                pattern.pattern_from_tensors(outlines, padded=True)
                parsed = load_garmentcode(pattern.spec, derive_flip=False)
                for side, code in (("left", "l"), ("right", "r")):
                    for h in ("f", "b"):
                        panel = parsed.panels.get("sleeve_" + code + h)
                        if panel is not None:
                            areas[side + "_" + h] = float(cut_area(panel))
            except (
                InvalidPatternDefError,
                FormatError,
                TypeError,
                ValueError,
                IndexError,
            ) as exc:
                if areas:
                    raise
                decoded["area_error"] = str(exc)
            ratios = decoded.get("ratios", {})
            record_json(
                cache,
                {
                    "rank": rank,
                    "surface": digest(mesh),
                    "seed": seed,
                    "decoded": decoded,
                    "areas": areas,
                    "ratios": ratios,
                },
            )
        saved = read(cache)
        records.append(
            {
                "rank": rank,
                "predicted_panels": saved["decoded"].get("panels"),
                "predicted_stitches": saved["decoded"].get("stitches"),
                "left_q": saved["ratios"].get("l"),
                "right_q": saved["ratios"].get("r"),
                **{
                    k: saved["areas"].get(k)
                    for k in ("left_f", "left_b", "right_f", "right_b")
                },
            }
        )
        atomic_table(a.out / "measurements.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "data", "enrollment", "body", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
