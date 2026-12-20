"""Frozen arc predictors on privileged training and held-out supplied outlines."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_arc_factors import effect
from audit_stitch_novelty import records
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_arc_targets import NEW, PRED
from paired_program_peers import archive
from predict_arc_targets import FIT, READERS, models
from predict_stitch_program import digest, read
from probe_mate_length import curve
from seam_fragments import signature
from train_arc_targets import descriptors, setup
from visual_gather_votes import FEATURES, PAIRING, features

from sewable.gen.train import target_of

PLAN = Path("docs/arc-target-transfer.md")
SCORES = "240e96aa5b3a12a1c40a8f69c2c9537946a53a889e296017ec769c34d3b267aa"


def group_hits(values, req):
    return np.logical_and.reduce([np.abs(values - t) * r / t <= 3 for t, r in req])


def summarize(values, groups):
    good = np.stack([group_hits(v, req) for v, req in zip(values, groups, strict=True)])
    return {
        str(k): int(good[:, :k].any(1).sum())
        for k in (1, 8, 32)
        if k <= values.shape[1]
    }


@torch.no_grad()
def measure(g, x, i, grid, nets):
    seq = [(op[0], op[1], 0) if op else 0 for op in g["relations"]]
    feats = descriptors(g, seq)
    if not feats:
        return None
    panels = {p["name"]: p for p in g["panels"]}
    groups = defaultdict(list)
    for pair, op in zip(g["stitches"], g["relations"], strict=True):
        if op and op[0] == "gather":
            a, b = pair[op[1]], pair[1 - op[1]]
            groups[a[0], b[0]].append(
                (op[2], float(curve(panels[b[0]], b[1]).length()))
            )
    if list(groups) != list(feats):
        raise ValueError("Wrong grouping")
    z = torch.from_numpy(np.stack(list(feats.values())))
    scores = {}
    for arm in READERS:
        im = x[(i - 1 + 250) % 500] if arm == "shift" else x[i - 1]
        if arm == "dark":
            im = torch.zeros_like(im)
        net = nets["interval" if arm == "shift" else arm]
        _, h = net(z, im.reshape(1, -1).expand(len(z), -1))
        if arm == "regression":
            v = (h.double().softmax(1) @ grid.log()).exp().clamp(1.1, 3.0)[:, None]
        else:
            v = grid[h.argsort(dim=1, descending=True, stable=True)[:, :32]]
        if not v.isfinite().all():
            raise ValueError("Nonfinite")
        scores[arm] = summarize(v.numpy(), groups.values())
    return {
        "n": len(groups),
        "sizes": sorted(map(len, groups.values())),
        "nonmodal": any(abs(t - 1.1) > 1e-6 for req in groups.values() for t, r in req),
        "scores": scores,
    }


def tables(rows):
    counts = []
    effects = []
    rng = np.random.default_rng(1212)
    for split, sub in (
        ("train", "gather"),
        ("train", "nonmodal"),
        ("val", "gather"),
        ("val", "nonmodal"),
        ("val", "eligible"),
    ):
        g = [
            r
            for r in rows
            if r[split]
            and (
                sub == "gather"
                or (r[split]["nonmodal"] and (sub != "eligible" or r["eligible"]))
            )
        ]
        n = len(g)
        if (
            split == "val"
            and sub != "gather"
            and n != {"eligible": 48, "nonmodal": 303}[sub]
        ):
            raise ValueError("Wrong subset")
        base = {
            "split": split,
            "subset": sub,
            "n": n,
            "groups": sum(r[split]["n"] for r in g),
        }
        hits = {}
        for m in READERS:
            for k in ("1",) if m == "regression" else ("1", "8", "32"):
                vals = [r[split]["scores"][m][k] for r in g]
                ok = np.array(
                    [int(v == r[split]["n"]) for v, r in zip(vals, g, strict=True)]
                )
                hits[m, k] = ok
                counts.append(
                    {
                        **base,
                        "method": m,
                        "top": k,
                        "passed": int(ok.sum()),
                        "correct": sum(vals),
                    }
                )
        if split == "val":
            w = rng.multinomial(n, np.full(n, 1 / n), size=10000)
            for m in ("dark", "shift", "point", "regression"):
                effects.append(
                    {
                        **base,
                        "method": "interval",
                        "control": m,
                        **effect(hits["interval", "1"] - hits[m, "1"], w),
                    }
                )
            if sub == "eligible":
                for m in READERS:
                    original = np.array([r["old"][m] for r in g])
                    effects.append(
                        {
                            **base,
                            "method": m,
                            "control": "generated",
                            **effect(hits[m, "1"] - original, w),
                        }
                    )
                for k in ("8", "32"):
                    effects.append(
                        {
                            **base,
                            "method": "oracle" + k,
                            "control": "interval",
                            **effect(hits["interval", k] - hits["interval", "1"], w),
                        }
                    )
    return {"arcsupply_hits.csv": counts, "arcsupply_pairs.csv": effects}


def run(feat, data, root, first, published):
    setup()
    out = root / "arc_target_transfer"
    prev = root / "arc_target_scores"
    pred = root / "arc_target_predictions"
    if (
        digest(prev / "all/done.json") != SCORES
        or digest(pred / "all/done.json") != NEW
        or digest(data / "paired.json") != PAIRING
    ):
        raise ValueError("Cohort mismatch")
    _, of = inputs(prev, "all", "grade_arc_targets")
    _, pf = inputs(pred, "all", "predict_arc_targets")
    groups = root / "vector_predictions"
    if digest(groups / "all/done.json") != PRED:
        raise ValueError("Changed groups")
    _, gf = inputs(groups, "all", "predict_gather_vectors")
    cfg = read(data / "paired.json")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "fit": FIT,
        "source": [SCORES, NEW, FEATURES, PAIRING, PRED],
        "engine": digest(Path("sewable/gen/train.py")),
        "helpers": signature(
            (
                "train_arc_targets",
                "predict_arc_targets",
                "grade_arc_targets",
                "audit_arc_factors",
                "audit_stitch_novelty",
                "probe_mate_length",
                "visual_gather_votes",
                "paired_program_peers",
                "draw_port_stream",
            )
        ),
    }

    def sig(name):
        return [of[name], pf[name], gf[name]]

    if published:
        record, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Different archive")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Different table")
        print("Reproduced supplied arc results")
        return
    grid, nets = models(root)
    sets = {}
    seen = set()
    n = 8 if first else 500
    for split, x in zip(("train", "val"), features(feat), strict=True):
        path = data / ("program." + split + ".jsonl")
        if digest(path) != cfg[split]["program"]["sha256"]:
            raise ValueError("Input mismatch")
        selected = list(islice(records(path), n))
        if len(selected) != n:
            raise ValueError("Missing inputs")
        for row in selected:
            if row["design_id"] in seen or row["split"] != split:
                raise ValueError("Repeated design")
            seen.add(row["design_id"])
        sets[split] = (selected, torch.from_numpy(x[:500]).float())

    def one(i, name):
        old = checked(prev, of, i)
        p = checked(pred, pf, i)
        if (
            p["design"] != sets["val"][0][i - 1]["design_id"]
            or old["input"][0] != pf[name]
        ):
            raise ValueError("Changed order")
        result = {}
        for split, (selected, x) in sets.items():
            result[split] = measure(
                json.loads(target_of(selected[i - 1])), x, i, grid, nets
            )
        v = result["val"]
        if bool(v and v["nonmodal"]) != bool(old["nonmodal"]):
            raise ValueError("Changed nonmodal subset")
        if old["eligible"] and (v["n"] if v else 0) != old["groups"]:
            raise ValueError("Different group count")
        if old["eligible"] and v:
            b = checked(groups, gf, i)
            if (
                p["input"][1] != gf[name]
                or sorted(len(z["slots"]) for z in b["plan"]["groups"]) != v["sizes"]
            ):
                raise ValueError("Group subdivision mismatch")
        return {
            "input": sig(name),
            "eligible": old["eligible"],
            "old": {m: old["scores"][m]["sewn"] for m in READERS},
            **result,
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "data", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
