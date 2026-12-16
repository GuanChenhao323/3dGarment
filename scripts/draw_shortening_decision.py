"""Use conditional image laws to choose a ratio before simultaneous closure."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_simultaneous import previous
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from simultaneous_closure import decode
from train_signed_feed import HIGH, LOW, K

from sewable.gen.stitch_program import compact

POLICIES = ("median", "window", "shortening")
U = 1 - LOW - np.arange(K) * (HIGH - LOW) / (K - 1)
GAP = abs(U[:, None] - U)
X = np.divide(6.0, GAP, out=np.full_like(GAP, np.inf), where=GAP > 0)
Y = np.minimum(U[:, None], U) * X + 3


def cost(d, r):
    if not (0 < d < np.inf and 0 < r < np.inf):
        raise ValueError("Bad arc lengths")
    return np.maximum(0.0, 1 - np.minimum(X / d, Y / r))


def choose(logp, d, r):
    p = np.exp(np.asarray(logp, dtype=float))
    if p.shape != (K,) or not np.isfinite(p).all() or abs(p.sum() - 1) > 1e-8:
        raise ValueError("Invalid law")
    mid = int((p.cumsum() < 0.5).sum())

    def best(loss):
        ix = np.flatnonzero(loss <= loss.min() + 1e-12)
        return int(ix[abs(ix - mid).argmin()])

    return {
        "median": mid,
        "window": best((GAP * d > 3) @ p),
        "shortening": best(cost(d, r) @ p),
    }


def decide(s, prob, vec):
    pred = s["paths"]["plain"]["pred"]["separate"]
    draft = vec["drafts"]["free"]
    prior = previous("separate", s, None)
    rules = prior["rules"]
    lengths = vec["drafts"]["late"].get("before", [])
    if (
        pred[0] != rules
        or len(rules) != len(lengths)
        or len(prob) != len(rules)
        or draft.get("before", []) != lengths
    ):
        raise ValueError("Unaligned generated pairs")
    result = {k: list(rules) for k in POLICIES}
    for j, rule in enumerate(rules):
        if not rule:
            continue
        _, side, ratio = rule
        a, b = lengths[j]
        ids = choose(prob[j][side], *((a, b) if side == 0 else (b, a)))
        if (
            ids["median"] != pred[2][j][side]
            or abs(1 / ratio - U[ids["median"]]) > 1e-10
        ):
            raise ValueError("Changed median")
        for k, val in ids.items():
            if val != ids["median"]:
                result[k][j] = ["gather", side, min(3.0, max(1.1, 1.0 / float(U[val])))]
    return result


def generate(draft, old, decisions):
    if decisions["median"] != old["rules"]:
        raise ValueError("Baseline drift")
    entries = {"median": old}
    owners = {}
    seen = {compact(old["rules"]): "median"}
    for k, rules in decisions.items():
        key = compact(rules)
        if key not in seen:
            geom, stats = decode(draft, rules)
            if geom["stitches"] != old["drawing"]["geometry"]["stitches"]:
                raise ValueError("Changed addresses")
            try:
                parse_output(compact(geom), "geometry")
            except ERRORS as e:
                d = {
                    "status": "generation_rejected",
                    "reason": str(e),
                    "geometry": geom,
                }
                ev = {"status": "generation_rejected"}
            else:
                d = {"status": "ok", "geometry": geom}
                ev = solve(d, {"independent": rules})["independent"]
            entries[k] = {"drawing": d, "solution": ev, "rules": rules, "stats": stats}
            seen[key] = k
        owners[k] = seen[key]
    return {"entries": entries, "owners": owners}


def run(vec, source, probe, root, first):
    out = root / "decision"
    if not root.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private outputs only")
    draw = root / "draw"
    sources = (vec, source, probe, draw)
    names = (
        "draw_panel_vectors",
        "draw_signed_feed",
        "probe_feed_images",
        "draw_simultaneous",
    )
    meta, ff = zip(
        *(inputs(p, "all", s) for p, s in zip(sources, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in sources]
    if (
        meta[3]["inputs"][:2] != hashes[:2]
        or meta[2]["draw"] != hashes[1]
        or meta[2]["trained"] != meta[1]["trained"]
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(Path("docs/shortening-decision.md")),
            "inputs": hashes,
            "helpers": {
                **meta[3]["helpers"],
                **signature(
                    (
                        *names,
                        "train_signed_feed",
                        "draw_port_stream",
                        "direct_gather_mode",
                        "compare_vertex_transfer",
                    )
                ),
            },
            "modules": meta[3]["modules"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "draw_shortening_decision")[1]
    saved = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in ff]
        v, s, p, j = [checked(d, f, i) for d, f in zip(sources, ff, strict=True)]
        if s["base"] != sig[0] or p["input"] != sig[1] or j["input"][:2] != sig[:2]:
            raise ValueError("Changed row")
        baseline = j["entries"][j["owners"]["separate"]]
        z = decide(s, p["probabilities"].get("image", []), v)
        result = generate(v["drafts"]["free"], baseline, z)
        row = json.loads(compact(dict(source=h, rank=i, input=sig, **result)))
        if old and i <= 8 and row != checked(out, old, i):
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("decision", i, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("vec", "source", "probe", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
