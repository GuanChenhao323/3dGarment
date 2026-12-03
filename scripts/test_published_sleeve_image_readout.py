"""Fit a photograph-only cap-intent readout on disjoint official training designs."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from adaptive_sleeve_handoff import arcs
from edit_matched_cap_intents import read
from learn_paired_sleeve_image_direction import features, load_vision, unit
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def register(a):
    split = (
        a.dataset.parent
        / "GarmentCodeData_v2_official_train_valid_test_data_split.json"
    )
    parts = read(split)
    if read(a.study / "registration.json")["split"] != digest(split):
        raise ValueError("Different official split")
    forbidden = {s.split("/")[-1] for k in ("test", "validation") for s in parts[k]}
    eligible = [
        s
        for s in parts["training"]
        if s.split("/")[1] == "default_body" and s.split("/")[-1] not in forbidden
    ]
    order = lambda s: hashlib.sha256(
        ("native-cap-photo-readout-v1/" + s).encode()
    ).digest()
    groups = {"plain": [], "gather": []}
    counts = Counter()
    seen = set()
    for relative in sorted(eligible, key=order)[:2400]:
        batch, _, sid = relative.split("/")
        if sid in seen:
            continue
        seen.add(sid)
        gid = relative.replace("/", "__")
        cached = (
            a.harvest / ("harvest_b" + batch.split("_")[-1]) / (gid + ".pattern.json")
        )
        if not cached.is_file():
            counts["uncached"] += 1
            continue
        rec = read(cached)
        d = rec["meta"]["design"]
        q = float(d["sleeve"]["connect_ruffle"]["v"])
        h = "plain" if q == 1 else "gather"
        if d["left"]["enable_asym"]["v"] or not 1 <= q <= 1.2 or len(groups[h]) == 32:
            continue
        names = (
            {p["name"] for p in rec["panels"]}
            if isinstance(rec["panels"], list)
            else set(rec["panels"])
        )
        if (
            not {f"{s}_sleeve_{t}" for s in ("right", "left") for t in ("f", "b")}
            <= names
        ):
            continue
        f = a.dataset / relative
        orig = f / (sid + "_specification.json")
        try:
            edges = arcs(load_garmentcode(read(orig)))
        except (KeyError, IndexError, ValueError):
            counts["unsupported"] += 1
            continue
        if len(edges) != 4:
            raise ValueError("Unexpected cap selection")
        params = f / (sid + "_design_params.yaml")
        design = load_yaml(params)["design"]
        leaf = float(design["sleeve"]["connect_ruffle"]["v"])
        if leaf != q or bool(design["left"]["enable_asym"]["v"]):
            raise ValueError("Training cache disagrees with source")
        img = f / (sid + "_render_front.png")
        groups[h].append(
            {
                "gid": gid,
                "photo": digest(img),
                "source": digest(orig),
                "params": digest(params),
            }
        )
        if all(len(group) == 32 for group in groups.values()):
            break
    if not all(len(g) == 32 for g in groups.values()):
        raise ValueError(
            f"Insufficient eligible training designs: {[len(g) for g in groups.values()]}"
        )
    tests = {"plain": [], "gather": []}
    for _, h, c, _ in roster(a):
        sid = c["gid"].split("__")[-1]
        if sid in seen or sid not in forbidden:
            raise ValueError("Training and test designs overlap")
        f = a.dataset.joinpath(*c["gid"].split("__"))
        tests[h].append(
            {"gid": c["gid"], "photo": digest(f / (sid + "_render_front.png"))}
        )
    record_json(
        a.out / "registration.json",
        {
            "split": digest(split),
            "window": digest(a.study / "registration.json"),
            "training": groups,
            "test": tests,
            "screened": len(seen),
            "missing": dict(counts),
            "primary": "vision_spatial nearest class centroid with true training labels; pixels, global and seeded permutation controls; scores do not read incoming CAD",
        },
    )


def classify(a):
    reg = read(a.out / "registration.json")
    if reg["window"] != digest(a.study / "registration.json"):
        raise ValueError("Changed test roster")
    model, processor, fingerprint = load_vision(a.model)
    record_json(
        a.out / "features_protocol.json",
        {
            "code": digest(Path(__file__)),
            "extractor": digest(
                Path(__file__).with_name("learn_paired_sleeve_image_direction.py")
            ),
            "model": fingerprint,
            "processor": digest(a.model / "preprocessor_config.json"),
            "registry": digest(a.out / "registration.json"),
        },
    )
    bank = {}
    for split, per in (
        ("training", a.per_class),
        ("test", 2 if a.per_class == 2 else 41),
    ):
        for h in ("plain", "gather"):
            vals = []
            for idx, c in enumerate(reg[split][h][:per]):
                f = a.dataset.joinpath(*c["gid"].split("__"))
                photo = f / (f.name + "_render_front.png")
                if digest(photo) != c["photo"]:
                    raise ValueError("Changed photograph")
                cache = a.out / f"{split}_{h}_{idx:02d}.npz"
                if not cache.exists():
                    import tempfile

                    with tempfile.NamedTemporaryFile(
                        dir=a.out, suffix=".npz", delete=False
                    ) as dest:
                        tmp = Path(dest.name)
                    try:
                        np.savez_compressed(tmp, **features(photo, model, processor))
                        tmp.replace(cache)
                    finally:
                        tmp.unlink(missing_ok=True)
                with np.load(cache, allow_pickle=False) as data:
                    vals.append({k: data[k] for k in data.files})
            bank[split, h] = vals
    rows = []
    for kind in ("vision_spatial", "vision_global", "pixels"):
        x = np.stack(
            [r[kind] for h in ("plain", "gather") for r in bank["training", h]]
        )
        labels = np.repeat(np.arange(2), a.per_class)
        for null, y in (
            (0, labels),
            (1, np.random.default_rng(173).permutation(labels)),
        ):
            mu = [x[y == k].mean(axis=0) for k in (0, 1)]
            direction = unit(mu[1] - mu[0])
            center = (mu[1] + mu[0]) / 2
            for h in ("plain", "gather"):
                for n, r in enumerate(bank["test", h], 1):
                    z = float((r[kind] - center) @ direction)
                    rows.append(
                        {
                            "history": h,
                            "rank": n,
                            "representation": kind,
                            "shuffled": null,
                            "score": z,
                            "selected": int(z > 0),
                            "correct": int((z > 0) == (h == "gather")),
                        }
                    )
    save(a.out / f"scores{a.per_class}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "classify"))
    for name in ("dataset", "study", "harvest", "model", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--per-class", choices=(2, 32), default=32, type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (register if a.stage == "register" else classify)(a)
