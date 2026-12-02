"""Run the published StEm-Net head on the registered real-valued sleeve study and its endpoint references."""

import argparse
import csv
import hashlib
from pathlib import Path
from statistics import fmean

import torch
from test_stemnet_cap_drapes import (
    decode,
    digest,
    encode_observation,
    model_context,
    read,
    weight_digest,
    write_once,
)


def infer(path, mesh, seed_key, model, params, normalizer):
    checksum = digest(mesh)
    seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:4], "big")
    if path.exists():
        old = read(path)
        if (old["mesh"], old["seed"]) != (checksum, seed):
            raise ValueError("Changed registered input")
        return old["labels"]
    with torch.inference_mode():
        _, latent = encode_observation(model, normalizer, mesh, seed, device="cpu")
        labels = decode(model, params, latent)
    write_once(path, dict(mesh=checksum, seed=seed, labels=labels))
    return labels


def factor(labels):
    return labels["factors"][1] if labels["sleeves"][1] else None


def case(a, gid, rank, cohort, manifest, model, params, normalizer):
    sid = gid.split("__")[-1]
    dest = a.out / sid
    dest.mkdir(exist_ok=True)
    old = read(a.root / "stemnet_fields" / (sid + ".json"))
    if old["id"] != gid:
        raise ValueError("Different existing parameter-head cohort")
    endpoints = []
    for arm in ("repair", "keep"):
        values = []
        for j in (0, 1):
            k = f"{arm}{j}"
            path = a.root / "candidates" / sid / arm / str(j) / "result.json"
            mesh = Path(read(path)["drape"]["final_mesh"])
            if digest(mesh) != manifest["renders"][k]["mesh"]:
                raise ValueError("Endpoint simulation changed")
            pred = infer(
                dest / (k + ".json"), mesh, gid + "/" + k, model, params, normalizer
            )
            v = factor(pred)
            if v is not None:
                values.append(v)
            yield dict(
                cohort=cohort,
                rank=rank,
                input=k,
                sample=j,
                visible=int(v is not None),
                direct=v,
                calibrated=None,
                original_gpu=factor(old["parameters"][k]),
            )
        endpoints.append(fmean(values) if len(values) == 2 else None)
    mesh = a.dataset.joinpath(*gid.split("__")) / (sid + "_sim.ply")
    for j in (0, 1):
        k = f"released{j}"
        pred = infer(
            dest / (k + ".json"), mesh, gid + "/" + k, model, params, normalizer
        )
        v = factor(pred)
        lo, hi = endpoints
        corrected = (
            None
            if None in (lo, hi, v) or abs(hi - lo) < 1e-6
            else max(1, min(2, 1 + 0.2 * (v - lo) / (hi - lo)))
        )
        yield dict(
            cohort=cohort,
            rank=rank,
            input="released",
            sample=j,
            visible=int(v is not None),
            direct=v,
            calibrated=corrected,
            original_gpu=None,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "source", "weights", "body", "out"):
        p.add_argument(k, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    original = read(a.root / "stemnet_0" / "protocol.json")
    current = dict(
        weights_md5=weight_digest(a),
        body=digest(a.body),
        model_source=digest(a.source / "models.py"),
    )
    if any(original[k] != v for k, v in current.items()):
        raise ValueError("Published baseline differs from the previous study")
    write_once(
        a.out / "protocol.json",
        dict(
            **current,
            device="cpu",
            script=digest(Path(__file__)),
            encoder=digest(Path(__file__).with_name("test_stemnet_cap_drapes.py")),
            threads=1,
        ),
    )
    torch.set_num_threads(1)
    model, params, normalizer = model_context(a, device="cpu")
    views = read(a.root / "images" / "summary.json")
    for cohort, group in (
        ("replication", "midpoint_replication/fields"),
        ("original", "field_interior_replay"),
    ):
        reg = read(a.root / group / "protocol.json")
        if (
            len(set(reg["cases"])) != 4
            or digest(a.root / "images" / "summary.json") != reg["images"]
        ):
            raise ValueError("Different registered endpoints")
        out = a.out / (cohort + ".csv")
        if out.exists():
            continue
        rows = []
        for rank, gid in enumerate(reg["cases"], 1):
            rows.extend(
                case(a, gid, rank, cohort, views[gid], model, params, normalizer)
            )
        if len(rows) != 24:
            raise ValueError("Incomplete head evaluation")
        with out.open("x", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
