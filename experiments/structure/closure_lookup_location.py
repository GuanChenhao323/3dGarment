"""Evaluate local lookup and constant amounts during image-only construction."""

import argparse
from pathlib import Path

import numpy as np
import torch
from draw_structural_closure import fixed

from experiments.structure import screen_projected_closure as screen

src = screen.src
prior = screen.prior
old = screen.old
model = screen.model
STUDY = "closure_lookup_location"
SPEC = Path("docs/closure-lookup-location.md")
ARCHIVES = {
    **prior.base.ARCHIVES,
    "image_closure/drawings": src.ARCHIVES["image_closure/drawings"],
    "neutral_lookup": "0a53b6eba4bae0cbddd9cec000829a19c8f8a015af25e0aaae5084966bc085a6",
}
CONTROLS = ("local", "fixed")
ARMS = ("predicted", "equal", *CONTROLS)


def commands(codes, rules):
    if (
        codes != rules["late"]
        or rules["equal10"] != [0] * len(codes)
        or rules["fixed"] != fixed(codes)
        or len(rules["local"]) != len(codes)
    ):
        raise ValueError("Stale commands")
    return {
        "predicted": codes,
        "equal": rules["equal10"],
        **{k: rules[k] for k in CONTROLS},
    }


def generate(ctx, i, items, sig):
    plan, raw, initial, lookup = items
    x = raw["drawings"][raw["owners"]["joint"]]
    saved = initial["drawings"]
    e = x["entries"]["separate"]
    if (
        lookup["input"][:2] != sig[:2]
        or raw["input"] != sig[0]
        or x["free"]["drawing"] != saved["free"]
        or e["drawing"] != saved["predicted"]
    ):
        raise ValueError("Different stream")
    policies = commands(e["rules"], lookup["rules"])
    net, images, cls, _, vec, _ = ctx
    t = plan["plans"]["joint"]["actions"]
    owners = {}
    requests = {}
    for k, c in policies.items():
        owner = (
            next((j for j, v in requests.items() if c == v), k) if k in CONTROLS else k
        )
        owners[k] = owner
        if owner == k:
            requests[k] = c
    drafts = prior.base.src.generate(net, images[i - 1 : i], t, vec, cls, e, requests)
    observed = {k: drafts[j] for k, j in owners.items()}
    if any(observed[k] != saved[k] for k in ARMS[:2]):
        raise ValueError("Replay drift")
    for k in CONTROLS:
        for j in ARMS:
            if policies[j] == policies[k] and observed[k] != observed[j]:
                raise ValueError("Identical program changed drawing")
    return {
        "same": {k: int(policies[k] == policies["predicted"]) for k in CONTROLS},
        "drawings": {k: observed[k] for k in CONTROLS},
    }


def evaluate(z, loc, ref):
    if loc["input"][0] != z["input"][2]:
        raise ValueError("Different signed source")
    scores = {}
    valid = {k: int(d["status"] == "ok") for k, d in z["drawings"].items()}
    if loc["scores"]:
        gt, decl = prior.base.reference(ref)
        truth = prior.base.expected(gt, decl)
        m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
        for k in ARMS[:2]:
            row = loc["scores"][k]
            scores[k] = {
                "after": {
                    "cut": row["cut"],
                    "rms": row["rms"],
                    "bad": row["over"]["bad"],
                }
            }
        for k, d in z["drawings"].items():
            p = src.radius.geometry(d)
            scores[k] = (
                {"after": screen.measure(p, m, gt, truth)} if p is not None else {}
            )
            if z["same"][k]:
                screen.check(scores[k]["after"], loc["scores"]["predicted"])
    return {
        **{k: loc[k] for k in ("key", "unseen", "novel")},
        "eligible": int(bool(scores)),
        "scores": scores,
        "same": z["same"],
        "valid": valid,
    }


def contrast(p, e, c):
    if not (len(p) == len(e) == len(c)):
        raise ValueError("Unpaired")
    return {
        "predicted": int(p.sum()),
        "equal": int(e.sum()),
        "control_pass": int(c.sum()),
        "predicted_wins": int((p & ~e).sum()),
        "predicted_losses": int((~p & e).sum()),
        "reproduced": int((p & ~e & c).sum()),
        "restored": int((~p & e & c).sum()),
        "extra": int((~p & ~e & c).sum()),
        "lost_common": int((p & e & ~c).sum()),
        "gain": int((p & ~c).sum()),
        "loss": int((~p & c).sum()),
    }


def decision(rows):
    test = [v for v in rows if v["group"] == "all" and v["mm"] == 20]
    if sorted(v["control"] for v in test) != sorted(CONTROLS):
        raise ValueError("Missing comparison")
    return int(all(v["gain"] > v["loss"] and v["cluster_lo"] > 0 for v in test))


def tables(rows):
    data = []
    for group, seq in screen.groups(rows):
        for h in prior.LIMITS:
            cols = {
                k: np.array(
                    [screen.hit(r["scores"].get(k, {}), h) for r in seq], dtype=bool
                )
                for k in ARMS
            }
            p = cols["predicted"]
            e = cols["equal"]
            x = np.stack([p.astype(int) - cols[k] for k in CONTROLS], axis=1)
            bounds = prior.interval(x)
            cluster = prior.cluster([v["key"] for v in seq], x.tolist())
            for k, (delta, lo, hi), s in zip(CONTROLS, bounds, cluster, strict=True):
                v = contrast(p, e, cols[k])
                if (
                    delta != s["delta_ppm"]
                    or v["gain"] - v["loss"] != v["predicted"] - v["control_pass"]
                ):
                    raise ValueError("Inconsistent contrasts")
                if (
                    group == "all"
                    and h == 20
                    and (v["predicted_wins"], v["predicted_losses"], v["predicted"])
                    != (23, 1, 60)
                ):
                    raise ValueError("Wrong baseline")
                data.append(
                    {
                        "group": group,
                        "n": len(seq),
                        "mm": h or "all",
                        "control": k,
                        "same": sum(r["same"][k] for r in seq),
                        "rejected": sum(1 - r["valid"][k] for r in seq),
                        **v,
                        "delta_ppm": int(delta),
                        "lo": int(lo),
                        "hi": int(hi),
                        "orders": s["groups"],
                        "cluster_lo": s["lo_ppm"],
                        "cluster_hi": s["hi_ppm"],
                    }
                )
    return {
        "closure_lookup_location.csv": data,
        "closure_lookup_location_gate.csv": [{"advance": decision(data)}],
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_vectors,
    trained,
    root,
    paired,
    refs,
    published,
):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    weights = [
        old.digest(p / "done.json")
        for p in (plain, relations, fit, prior_vectors, trained)
    ]
    if weights != old.read(root / "draw/protocol.json")["weights"]:
        raise ValueError("Changed weights")
    out = root / STUDY
    pred = out / "drawings"
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "paired": old.digest(paired / "paired.json"),
        "generator": old.digest(Path(model.__file__)),
        "helpers": model.signature(
            ("draw_structural_closure", "witness_closure", "draw_panel_vectors")
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        pred.mkdir(exist_ok=True)
        old.record_json(pred / "protocol.json", stamp)
    if old.read(pred / "protocol.json") != stamp:
        raise ValueError("Drift")
    if not published:
        ctx = model.context(
            features,
            data,
            serial,
            plain,
            relations,
            fit,
            prior_vectors,
            trained,
            paired,
        )
        for part, n in (("first", 8), ("all", 500)):
            draws = []
            for i in range(1, n + 1):
                sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
                items = [old.checked(p, f, i) for p, f in arc]
                draws.append({"rank": i, "input": sig, **generate(ctx, i, items, sig)})
                if i % 100 == 0:
                    print("draw", i, flush=True)
            model.save(pred, part, draws, False)
        del ctx
    for part in ("first", "all"):
        old.base.check(pred, part)
    idx = old.bind(root / prior.STUDY, screen.ORIGINAL)
    tag = old.read(root / prior.STUDY / "protocol.json")
    if tag["refs"] != old.digest(refs) or tag["paired"] != stamp["paired"]:
        raise ValueError("Wrong targets")
    info = {
        **stamp,
        "screen": old.digest(Path(screen.__file__)),
        "location": screen.ORIGINAL,
        "refs": tag["refs"],
        "pred": old.digest(pred / "all/done.json"),
    }
    if not published:
        old.record_json(out / "protocol.json", info)
    if old.read(out / "protocol.json") != info:
        raise ValueError("Stale inputs")
    cohort = old.cohort(paired, refs)
    files = old.bind(pred, info["pred"])
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            name = f"case_{i:03d}.json"
            z = old.checked(pred, files, i)
            loc = old.checked(root / prior.STUDY, idx, i)
            if z["input"] != [f[name] for _, f in arc]:
                raise ValueError("Reordered draws")
            rows.append(
                {
                    "rank": i,
                    "input": [files[name], idx[name]],
                    **evaluate(z, loc, cohort[i - 1]),
                }
            )
            if i % 100 == 0:
                print("grade", i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_vectors",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
