"""Apply the released StEm-Net parameter head to the same unmarked reference drapes."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from run_chunked_validation import digest, select_card


def read(path):
    return json.loads(path.read_text())


def write_once(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Different baseline registration at {path}")
        return
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def decode(model, params, latent):
    values = model.classify_latents(latent)["predicted_parameters"]
    design = params._prediction_to_multiple_yaml(values, differentiable=False)[0][
        "design"
    ]
    left = design["left"] if design["left"]["enable_asym"]["v"] else design
    upper = design["meta"]["upper"]["v"]
    sides = [left["sleeve"], design["sleeve"]]
    factors = [float(s["connect_ruffle"]["v"]) for s in sides]
    visible = [
        upper in ("Shirt", "FittedShirt") and not bool(s["sleeveless"]["v"])
        for s in sides
    ]
    choices = [
        None if not present or f == 1.1 else int(f > 1.1)
        for f, present in zip(factors, visible, strict=True)
    ]
    return {
        "upper": upper,
        "sleeves": visible,
        "factors": factors,
        "action": choices[0] if choices[0] == choices[1] else None,
    }


def oriented_samples(mesh, seed):
    from src.util.inference_common import PCD_PTS_NUM

    points, face = trimesh.sample.sample_surface(mesh, PCD_PTS_NUM, seed=seed)
    return np.c_[points, mesh.face_normals[face], np.zeros(len(face))]


def encode_observation(model, normalizer, mesh_path, seed, *, device="cuda"):
    mesh = normalizer.normalize(trimesh.load(mesh_path, process=False))
    inputs = oriented_samples(mesh, seed)
    samples = torch.as_tensor(inputs, device=device, dtype=torch.float32).unsqueeze(0)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    with torch.no_grad():
        _, anchor = model.run_kl(model.garment_encoder(samples), deterministic=True)
    return mesh, anchor


def predict(model, params, normalizer, mesh_path, seed, steps):
    mesh, anchor = encode_observation(model, normalizer, mesh_path, seed)
    with torch.no_grad():
        initial = decode(model, params, anchor)
    if not steps:
        return {"initial": initial}
    from run_tto_delta_on_test_set import prepare_queries

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    q, udf = prepare_queries(mesh, 2048, "cuda", torch.float32)
    delta = torch.zeros_like(anchor, requires_grad=True)
    optim = torch.optim.Adam([delta], lr=0.001)
    for _ in range(steps):
        optim.zero_grad()
        latent = anchor + delta
        loss = torch.nn.functional.mse_loss(
            model.decode3d(latent, q).squeeze(-1).flatten(), udf
        )
        loss = loss + delta.square().mean() + 0.0005 * latent.square().mean()
        loss.backward()
        optim.step()
    with torch.no_grad():
        return {"initial": initial, "optimized": decode(model, params, anchor + delta)}


def weight_digest(a):
    with a.weights.open("rb") as f:
        h = hashlib.md5()
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    if h.hexdigest() != "5f36efdd8ceeebb57a6b0ac9a841c3ff":
        raise ValueError("Unexpected StEm-Net checkpoint")
    return h.hexdigest()


def model_context(a, *, device="cuda"):
    os.chdir(a.source)
    sys.path[:0] = [
        str(a.source),
        str(a.source / "src/external/Hunyuan3D"),
        str(a.source / "src/external/GarmentCode"),
    ]
    from models import _strip_state_dict_keys, load_model
    from src.util.inference_common import (
        BOUNDARY_PERCENTAGE,
        DESIGN_PARAMS_PATH,
        IMPORTANCE_PERCENTAGE,
        LATENT_QUERY_NUM,
    )
    from src.util.udf_sampling import Normalizer

    model, params = load_model(
        str(a.weights),
        device,
        LATENT_QUERY_NUM,
        IMPORTANCE_PERCENTAGE,
        BOUNDARY_PERCENTAGE,
        DESIGN_PARAMS_PATH,
    )
    model.eval().requires_grad_(False)
    metadata = torch.load(a.weights, map_location="meta", weights_only=False)
    saved = _strip_state_dict_keys(metadata["state_dict"])
    loaded = {id(p) for n, p in model.named_parameters(remove_duplicate=False)
              if n in saved and p.shape == saved[n].shape}
    params_missing = [n for n, p in model.named_parameters(remove_duplicate=False)
                      if not n.startswith("box_encoder.") and id(p) not in loaded]
    if params_missing:
        raise ValueError(f"Unloaded inference parameters ({len(params_missing)}): {params_missing[:5]}")
    return model, params, Normalizer(str(a.body))


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    views = read(a.images / "summary.json")
    if read(a.images / "protocol.json")["reference"] != digest(a.references / "summary.json"):
        raise ValueError("Image and surface rosters differ")
    write_once(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "weights_md5": weight_digest(a),
        "model_source": digest(a.source / "models.py"), "body": digest(a.body),
        "images": digest(a.images / "summary.json"), "steps": a.steps, "midpoint": 1.1,
        "encoder_seed": "first 32 bits of SHA256(donor/arm-and-repeat) for point samples and encoder",
    })
    model, params, normalizer = model_context(a)
    for gid in list(views)[: a.limit]:
        sid = gid.split("__")[-1]
        for label in ("plain", "gather"):
            for i in range(2):
                key = label + str(i)
                out = a.out / (sid + "_" + key + ".json")
                if out.exists():
                    if read(out)["id"] != [gid, key]:
                        raise ValueError("Saved case has different identity")
                    continue
                meta = views[gid]["renders"].get(key)
                prediction = {}
                if meta:
                    rec = read(a.references / sid / label / str(i) / "result.json")
                    mesh = Path(rec["drape"]["final_mesh"])
                    if (
                        digest(mesh) != meta["mesh"]
                        or rec["protocol"]["id"] != gid
                        or rec["protocol"]["repeat"] != i
                    ):
                        raise ValueError("Different reference mesh")
                    seed = int.from_bytes(
                        hashlib.sha256((gid + "/" + key).encode()).digest()[:4], "big"
                    )
                    prediction = predict(model, params, normalizer, mesh, seed, a.steps)
                write_once(out, {"id": [gid, key], "predictions": prediction})
    if a.limit is None or a.limit >= len(views):
        counts = {}
        for mode in ("initial", "optimized") if a.steps else ("initial",):
            correct = []
            for gid in views:
                sid = gid.split("__")[-1]
                correct.append(
                    sum(
                        read(a.out / (sid + "_" + label + str(i) + ".json"))[
                            "predictions"
                        ]
                        .get(mode, {})
                        .get("action")
                        == choice
                        for label, choice in (("plain", 0), ("gather", 1))
                        for i in range(2)
                    )
                )
            counts[mode] = {
                "queries": sum(correct),
                "garments": sum(v == 4 for v in correct),
            }
        write_once(a.out / "summary.json", {"n": len(views), "counts": counts})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "references", "source", "weights", "body", "out"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--steps", type=int, choices=(0, 1000), default=0)
    p.add_argument("--limit", type=int)
    p.add_argument("--idle-card", action="store_true")
    args = p.parse_args()
    if args.idle_card:
        with select_card(min_free_gib=16, idle_only=True) as (uid, _):
            os.environ["CUDA_VISIBLE_DEVICES"] = uid
            print(f"Admitted idle GPU {uid}", flush=True)
            run(args)
    else:
        run(args)
