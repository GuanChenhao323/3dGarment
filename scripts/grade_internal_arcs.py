"""Grade the preselected internal arc models once on held-out training designs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from fit_internal_arcs import ARMS, SEED, Head, images, indices, load, setup
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature


def shifted(x, subset):
    if len(subset) % 2:
        raise ValueError("Expected an even split")
    dest = torch.tensor(subset)
    result = x.clone()
    result[dest] = x[dest.roll(len(dest) // 2)]
    return result


@torch.no_grad()
def infer(d, m, x, ids, z):
    grid = torch.tensor(m["grid"], dtype=torch.float64)
    out = {}
    for arm in ARMS:
        info = m["models"][arm]
        model = Head(len(grid))
        for epoch in sorted({info["chosen"], max(map(int, info["history"]))}):
            model.load_state_dict(
                torch.load(
                    d / f"{arm}_{epoch}.pt", weights_only=True, map_location="cpu"
                )
            )
            model.eval()
            for kind in ("dark",) if arm.endswith("_dark") else ("image", "shift"):
                im = x[kind]
                h = torch.cat(
                    [
                        model(z[ix], im[ids[ix]])[1]
                        for ix in torch.arange(len(z)).split(512)
                    ]
                )
                if not torch.isfinite(h).all():
                    raise ValueError("Nonfinite scores")
                top = torch.argsort(h, dim=1, descending=True, stable=True)[:, :8]
                label = arm + ("_shift" if kind == "shift" else "") + "_" + str(epoch)
                out[label + "_index"] = top.numpy()
                if arm.startswith("hit_"):
                    out[label + "_prob"] = torch.sigmoid(
                        h.max(1).values.double()
                    ).numpy()
    return out


def aggregate(ids, truth, grid, proposals):
    t = truth[:, 0]
    scale = truth[:, 1] / t
    target = np.abs(grid[None, :] - t[:, None]) * scale[:, None] <= 3
    u, j = np.unique(ids, return_inverse=True)
    n = np.bincount(j)

    def sums(v):
        return np.bincount(j, weights=v, minlength=len(u))

    nonmodal = sums(abs(t - 1.1) > 1e-6) > 0
    valid = sums(target.any(1)) == n
    metrics = {}
    for token, top in proposals.items():
        if not token.endswith("_index"):
            continue
        name = token[:-6]
        ok = np.take_along_axis(target, top, axis=1)
        correct = sums(ok[:, 0])
        metrics[name] = {
            "whole": (correct == n).astype(int),
            "count": correct,
            "rate": correct / n,
            "eight": (sums(ok.any(1)) == n).astype(int),
            "mae": sums(abs(np.log(grid[top[:, 0]] / t))) / n,
            "hits": ok[:, 0],
            "confidence": proposals.get(name + "_prob"),
        }
    return u, j, n, nonmodal, valid, metrics


def ece(p, good):
    if not np.isfinite(p).all() or np.min(p) < 0 or np.max(p) > 1:
        raise ValueError("Invalid probability")
    bins = np.minimum(9, (p * 10).astype(int))
    rows = []
    for b in range(10):
        flag = bins == b
        if flag.any():
            rows.append(
                {
                    "decile": b,
                    "groups": int(flag.sum()),
                    "mean": round(float(p[flag].mean()), 6),
                    "observed": round(float(good[flag].mean()), 6),
                }
            )
    return float(
        sum(abs((p - good)[bins == b].sum()) for b in range(10)) / len(p)
    ), rows


def contrasts():
    out = [("hit_mask", "mass_full")]
    for obj in ("mass", "hit"):
        for arm in ("mask", "full"):
            trial = obj + "_" + arm
            out += [(trial, obj + "_dark"), (trial, trial + "_shift")]
        out.append((obj + "_mask", obj + "_full"))
    out.extend([("hit_" + k, "mass_" + k) for k in ("mask", "full", "dark")])
    return out


def tables(m, ids, truth, proposals):
    curve = []
    scores = []
    effects = []
    calibration = []
    grid = np.array(m["grid"])
    u, j, n, nonmodal, valid, metrics = aggregate(ids, truth, grid, proposals)
    for arm in ARMS:
        fit = m["models"][arm]
        for k in sorted(map(int, fit["history"])):
            for split in ("fit", "select"):
                curve.append(
                    {
                        "arm": arm,
                        "epoch": k,
                        "chosen": int(k == fit["chosen"]),
                        "split": split,
                        **fit["history"][str(k)][split],
                    }
                )
    rng = np.random.default_rng(SEED)
    for subset, ix in (("nonmodal", nonmodal), ("gather", np.ones(len(u), dtype=bool))):
        ng = int(ix.sum())
        if not ng:
            raise ValueError("Empty evaluation set")
        w = rng.multinomial(ng, np.full(ng, 1 / ng), size=10000).astype(float)
        for stage in ("selected", "last"):
            arms = {}
            for arm, fit in sorted(m["models"].items()):
                epoch = (
                    fit["chosen"]
                    if stage == "selected"
                    else max(map(int, fit["history"]))
                )
                for method in (
                    (arm,) if arm.endswith("_dark") else (arm, arm + "_shift")
                ):
                    v = metrics[method + "_" + str(epoch)]
                    arms[method] = v
                    brier = cal = ""
                    if v["confidence"] is not None:
                        p = v["confidence"][ix[j]]
                        good = v["hits"][ix[j]]
                        brier = round(float(np.mean((p - good) ** 2)), 6)
                        ec, points = ece(p, good)
                        cal = round(ec, 6)
                        if stage == "selected":
                            calibration.extend(
                                {"subset": subset, "method": method, **r}
                                for r in points
                            )
                    scores.append(
                        {
                            "subset": subset,
                            "stage": stage,
                            "method": method,
                            "epoch": epoch,
                            "n": ng,
                            "groups": int(n[ix].sum()),
                            "grid": int(valid[ix].sum()),
                            "whole": int(v["whole"][ix].sum()),
                            "correct": int(v["count"][ix].sum()),
                            "fraction": round(float(v["rate"][ix].mean()), 7),
                            "eight": int(v["eight"][ix].sum()),
                            "mae": round(float(v["mae"][ix].mean()), 7),
                            "brier": brier,
                            "ece": cal,
                        }
                    )
            pairs = contrasts()
            for key in ("whole", "rate"):
                dif = np.stack(
                    [(arms[a][key] - arms[b][key])[ix] for a, b in pairs], axis=1
                )
                factor = 100 / ng if key == "rate" else 1
                lower, upper = np.percentile((w @ dif) * factor, [2.5, 97.5], axis=0)
                for k, (a, b) in enumerate(pairs):
                    delta = dif[:, k]
                    effects.append(
                        {
                            "subset": subset,
                            "stage": stage,
                            "metric": key,
                            "arm": a,
                            "control": b,
                            "n": ng,
                            "gain": int(sum(delta > 0)),
                            "loss": int(sum(delta < 0)),
                            "delta": round(float(delta.sum() * factor), 6),
                            "lo": round(float(lower[k]), 6),
                            "hi": round(float(upper[k]), 6),
                        }
                    )
    idx = {
        (r["arm"], r["control"]): r
        for r in effects
        if r["subset"] == "nonmodal"
        and r["stage"] == "selected"
        and r["metric"] == "whole"
    }
    p = idx["hit_mask", "mass_full"]
    passes = [
        k
        for k in ("hit_mask", "mass_mask", "mass_full", "hit_full")
        if min(idx[k, k.split("_")[0] + "_dark"]["lo"], idx[k, k + "_shift"]["lo"]) > 0
    ]
    advance = (
        p["delta"] >= 5
        and p["lo"] > 0
        and min(idx["hit_mask", k]["delta"] for k in ("hit_dark", "hit_mask_shift")) > 0
    )
    gate = {
        "delta": p["delta"],
        "lo": p["lo"],
        "hi": p["hi"],
        "advance": int(advance),
        "image_supported": "+".join(passes) or "none",
    }
    return {
        "arcinner_history.csv": curve,
        "arcinner_check.csv": scores,
        "arcinner_effects.csv": effects,
        "arcinner_calibration.csv": calibration,
        "arcinner_gate.csv": [gate],
    }


def run(feat, root, first, published):
    setup()
    src, m, split = load(root, first)
    path = root / "arc_internal_grade" / ("first" if first else "all")
    if not first and not published:
        pilot = path.parent / "first"
        proof = read(pilot / "done.json")
        if proof["training"] != digest(load(root, True)[0] / "done.json") or proof[
            "code"
        ] != digest(Path(__file__)):
            raise ValueError("Changed pilot")
    x = images(feat, split, first)
    with np.load(src / "groups.npz", allow_pickle=False) as f:
        all_ids = torch.from_numpy(f["ids"])
        ix = indices(all_ids, split["check"])
        ids = all_ids[ix]
        z = torch.from_numpy(f["z"])[ix]
    im = {"image": x, "dark": torch.zeros_like(x), "shift": shifted(x, split["check"])}
    predicted = infer(src, m, im, ids, z)
    archive = path / "predictions.npz"
    if not published:
        path.mkdir(parents=True, exist_ok=True)
        with archive.open("xb") as f:
            np.savez_compressed(f, **predicted)
    with np.load(archive, allow_pickle=False) as checked:
        if set(checked.files) != set(predicted) or any(
            not np.array_equal(checked[k], v) for k, v in predicted.items()
        ):
            raise ValueError("Prediction replay failed")
    with np.load(src / "groups.npz", allow_pickle=False) as f:
        truth = f["y"][ix.numpy()]
    reports = tables(m, ids.numpy(), truth, predicted)
    info = {
        "code": digest(Path(__file__)),
        "training": digest(src / "done.json"),
        "helpers": signature(("fit_internal_arcs", "check_plan_evidence")),
        "predictions": digest(archive),
        "tables": {},
    }
    for name, rows in reports.items():
        file = path / name
        blob = render(rows)
        if not published:
            with file.open("xb") as f:
                f.write(blob)
        if file.read_bytes() != blob or (
            published and (Path("reports") / name).read_bytes() != blob
        ):
            raise ValueError("Table mismatch")
        info["tables"][name] = digest(file)
        if not first and not published:
            print(name, digest(file))
    if published:
        if info != read(path / "done.json"):
            raise ValueError("Changed grading receipt")
        print("Recomputed held-out decisions and reports")
    else:
        record_json(path / "done.json", info)
        print(
            "internal check", len(split["check"]), len(ids), digest(path / "done.json")
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
