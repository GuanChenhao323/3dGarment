"""Fit a mirror-antisymmetric readout of the archived rendering on distinct training designs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from audit_frozen_native_side_intents import samples
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from PIL import Image
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table
from transfer_sleeve_witnesses import cap_edges


def visual_difference(path):
    if path.name.endswith("_render_front.png"):
        direction = 1
    elif path.name.endswith("_render_back.png"):
        direction = -1
    else:
        raise ValueError("Unknown camera orientation")
    with Image.open(path) as im:
        if im.width != im.height:
            raise ValueError("Unknown image aspect ratio")
        grey = (
            np.asarray(
                im.convert("L").resize((64, 64), Image.Resampling.BOX), dtype=float
            )
            / 255
        )
    top = grey[:32]
    dy, dx = np.gradient(top)
    bands = []
    for data in (top, np.hypot(dx, dy)):
        diff = data[:, :32] - np.fliplr(data[:, 32:])
        pool = diff.reshape(8, 4, 8, 4).mean(axis=(1, 3)).ravel()
        bands.append(pool / max(np.linalg.norm(pool), 1e-12))
    return direction * np.concatenate(bands)


def train(a, forbidden):
    images = []
    outcomes = []
    records = []
    seen = set()
    h = hashlib.sha256()
    with a.train.open("rb") as f:
        for line in f:
            h.update(line)
            row = json.loads(line)
            sid = row["garment_id"].split("__")[-1]
            if sid in seen:
                continue
            if sid in forbidden:
                raise ValueError("Training/evaluation design overlap")
            seen.add(sid)
            if len(cap_edges(json.loads(row["geometry_text"]))) == 4:
                folder = a.dataset.joinpath(*row["garment_id"].split("__"))
                config = folder / (sid + "_design_params.yaml")
                d = load_yaml(config)["design"]
                if d["left"]["enable_asym"]["v"]:
                    left_gathered, right_gathered = (
                        p["sleeve"]["connect_ruffle"]["v"] > 1 for p in (d["left"], d)
                    )
                    if left_gathered != right_gathered:
                        img = Path(row["images"][0])
                        images.append(visual_difference(img))
                        outcomes.append(1 if left_gathered else -1)
                        records.append((sid, digest(config), digest(img)))
            if len(seen) == 512:
                break
    if len(seen) != 512 or set(outcomes) != {-1, 1}:
        raise ValueError("Insufficient registered training examples")
    return (
        np.stack(images),
        np.array(outcomes),
        {"prefix": h.hexdigest(), "unique": len(seen), "enrolled": records},
    )


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    _, records = samples(a.clean)
    cases = read(a.edits / "protocol.json")["cases"]
    actions = {
        (int(r["rank"]), r["damage"], r["mask"]): r
        for r in table(a.edits / "damage_action_bank.csv")
    }
    incoming = {c["rank"] for c in cases.values()}
    test = {
        rank: (gid, row)
        for rank, (gid, (row, _)) in enumerate(records.items(), 1)
        if rank in incoming
    }
    x, y, info = train(a, {gid.split("__")[-1] for gid, _ in test.values()})
    rng = np.random.default_rng(323)

    def fit(t):
        return x[t == 1].mean(axis=0) - x[t == -1].mean(axis=0)

    w = fit(y)
    wp = fit(rng.permutation(y))
    majority = "10" if y.sum() > 0 else "01"
    info.update(
        train_left=int((y == 1).sum()),
        train_right=int((y == -1).sum()),
        script=digest(Path(__file__)),
        edits=digest(a.edits / "protocol.json"),
        clean=digest(a.clean / "batch_protocol.json"),
        seed=323,
    )
    record_json(a.out / "protocol.json", info)
    rows = []
    for rank, (_, row) in test.items():
        image = Path(row["images"][0])
        c = cases[f"r{rank:03}_left"]
        if digest(image) != c["original_image"]:
            raise ValueError("Different original rendering")
        z = visual_difference(image)
        votes = {
            "render": "10" if z @ w > 0 else "01",
            "permuted": "10" if z @ wp > 0 else "01",
            "train_majority": majority,
            "always_left": "10",
            "always_right": "01",
        }
        for side in ("left", "right"):
            for m, mask in votes.items():
                arow = actions[rank, side, mask]
                if arow["source"] != c["source"]:
                    raise ValueError("Changed source")
                rows.append(
                    {
                        "rank": rank,
                        "damaged_side": side,
                        "source": c["source"],
                        "method": m,
                        "selected": mask,
                        "correct": int(mask == c["source"]),
                        "joint": int(arow["joint"]),
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("train", "dataset", "clean", "edits", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
