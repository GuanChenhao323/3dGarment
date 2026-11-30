"""Score the released garment-parameter head on registered skirt target and candidate surfaces."""

import argparse
import hashlib
import math
import os
from pathlib import Path

import torch

from run_chunked_validation import digest, select_card
from test_stemnet_cap_drapes import encode_observation, model_context, read, weight_digest, write_once


def predict(folder, key, model, params, normalizer):
    result = read(folder / "result.json")
    if "drape" not in result:
        return {"mesh": None, "factor": None, "bottom": None}
    mesh = Path(result["drape"]["final_mesh"])
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
    with torch.no_grad():
        _, z = encode_observation(model, normalizer, mesh, seed)
        raw = model.classify_latents(z)["predicted_parameters"]
        design = params._prediction_to_multiple_yaml(raw, differentiable=False)[0]["design"]
    factor = float(design["skirt"]["ruffle"]["v"])
    if not math.isfinite(factor):
        raise ValueError("Nonfinite released-head prediction")
    return {"mesh": digest(mesh), "seed": seed, "bottom": design["meta"]["bottom"]["v"],
            "factor": factor}


def nearest(value, keep, undo):
    if None in (value, keep, undo):
        return None
    distances = [abs(value - keep), abs(value - undo)]
    if distances[0] == distances[1]:
        return None
    return ("keep", "undo")[distances.index(min(distances))]


def run(a):
    targets = a.study / "targets"
    ids = read(targets / "protocol.json")["ids"]
    a.out.mkdir(parents=True, exist_ok=True)
    write_once(a.out / "protocol.json", {
        "ids": ids, "target_protocol": digest(targets / "protocol.json"),
        "source": digest(Path(__file__)), "weights_md5": weight_digest(a),
        "body": digest(a.body), "physical_factors": [1.05, 1.0],
        "materials": [0, 15], "forms": [100, 90], "category": "Skirt2",
        "sampling": "independent seed from garment ID, form, role, action and repeat",
    })
    model, params, normalizer = model_context(a)
    rows = []
    for gid in ids:
        sid = gid.split("__")[-1]
        for form in (100, 90):
            key = f"{gid}/{form}"
            folder = (targets if form == 100 else a.study / "form90/90") / sid
            candidates = {}
            for material in (0, 15):
                library = ("ref_" if form == 100 else "diagnostic_") + str(material)
                candidates[str(material)] = {
                    arm: predict(a.study / library / sid / arm, f"{key}/{library}/{arm}",
                                 model, params, normalizer) for arm in ("keep", "undo")
                }
            for arm in ("keep", "undo"):
                for repeat in ("0", "1"):
                    obs = predict(folder / arm / repeat, f"{key}/target/{arm}/{repeat}",
                                  model, params, normalizer)
                    raw = nearest(obs["factor"], 1.05, 1.0)
                    actions = {"direct": raw if obs["bottom"] == "Skirt2" else None,
                               "given_family": raw}
                    for mat, refs in candidates.items():
                        actions[f"candidate_{mat}"] = nearest(
                            obs["factor"], refs["keep"]["factor"], refs["undo"]["factor"])
                    rows.append({"id": gid, "form": form, "truth": arm, "repeat": repeat,
                                 "observation": obs, "references": candidates, "actions": actions})
    write_once(a.out / "summary.json", {"rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "source", "weights", "body", "out"):
        parser.add_argument("--" + name, required=True, type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    with select_card(min_free_gib=16, idle_only=True) as (uuid, _):
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        run(args)
