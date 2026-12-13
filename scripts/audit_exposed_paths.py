"""Replay every count-compatible unseen path with exposed geometry and fixed predictions."""

import argparse
import json
from pathlib import Path

import torch
from audit_unseen_beams import ARMS, assess, summarize
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_exposed_vectors import setup
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from free_boundary_lengths import optimize, restore
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact


def compare(i, p, beam, ref, ctx):
    net, x, cls, rec, old, new = ctx
    image = x[i - 1 : i]
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    drawings = {}
    paths = {}
    proof = {}
    for m in ARMS:
        paths[m] = []
        for j, v in enumerate(beam["paths"][m]):
            tag = f"{m}_{j}"
            row = dict(v)
            paths[m].append(row)
            if not v["count"]:
                if tag in beam["proof"] or v["complete"]:
                    raise ValueError("Unexpected path")
                continue
            before = beam["proof"][tag]
            tokens = p[m]["beam"][j]["actions"]
            key = before["draft"]
            if key not in drawings:
                raw = render_choice(net, image, cls, rec, tokens, i, 1.1)
                pair = [
                    proposals(
                        net,
                        image,
                        tokens,
                        a,
                        cls,
                        raw["drawing"],
                        raw["rules"].get("independent", []),
                    )["free"]["drawing"]
                    for a in (old, new)
                ]
                if beam["drawings"][key] != pair[0]:
                    raise ValueError("Original drawing drift")
                drawings[key] = pair[1]
            draft = drawings[key]
            stats, detail = assess(draft, ref, truth, target, before["codes"])
            row.update(stats, exact_complete=v["exact"] * stats["complete"])
            if row["complete"]:
                pattern = parse_output(compact(draft["geometry"]), "geometry")[0]
                ops = detail["initial"]["ops"]
                witness = optimize(pattern, ops, turn=True, hard=True)
                if witness is not None:
                    q = restore(pattern, witness)
                    if any(residual(q, o) > 3.00001 for o in ops):
                        raise ValueError("Invalid witness")
                detail["lp"] = witness
            proof[tag] = detail
    return {"drawings": drawings, "paths": paths, "proof": proof}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    pred,
    beam,
    paired,
    refs,
    out,
    first,
):
    ctx = setup(features, data, serial, plain, relations, fit, prior, trained)
    part = "first" if first else "all"
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
    bm, bf = inputs(beam, part, "audit_unseen_beams")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["paired"] != digest(paired / "paired.json")
        or bm["inputs"][0] != digest(pred / "all/done.json")
        or bm["vector"] != digest(prior / "done.json")
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **bm["helpers"],
                **signature(
                    (
                        "draw_exposed_vectors",
                        "train_exposed_vectors",
                        "audit_unseen_beams",
                        "free_boundary_lengths",
                    )
                ),
            },
            "fit": digest(trained / "done.json"),
            "refs": digest(refs),
            "beam": digest(beam / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    records = cohort(paired, refs)
    rows = []
    sealed = {}
    for name in sorted(k for k in bf if k.startswith("case_")):
        i = int(name[5:8])
        b = checked(beam, bf, i)
        p = checked(pred, pf, i)
        if b["input"][0] != pf[name]:
            raise ValueError("Changed path")
        r = compare(i, p, b, records[i - 1], ctx)
        f = out / name
        record_json(
            f, json.loads(compact({"source": stamp, "rank": i, "input": bf[name], **r}))
        )
        sealed[name] = digest(f)
        rows.append((b["paths"], r))
        if len(rows) % 10 == 0:
            print(len(rows), flush=True)
    if len(rows) != (8 if first else 93):
        raise ValueError("Wrong cohort")
    stats = []
    for m in ARMS:
        changes = []
        for prev, r in rows:
            for j, (a, b) in enumerate(zip(prev[m], r["paths"][m], strict=True)):
                if a["complete"] or b["complete"]:
                    sol = r["proof"][f"{m}_{j}"].get("lp")
                    changes.append(
                        (
                            int(a["complete"] and b["complete"]),
                            int(b["complete"] and not a["complete"]),
                            int(a["complete"] and not b["complete"]),
                            int(sol is not None and sol["radius"] <= 10.00001),
                        )
                    )
        stats.append(
            {
                "support": "unseen_other",
                "method": m,
                "n": len(rows),
                **{
                    k: sum(t[j] for t in changes)
                    for j, k in enumerate(("kept", "gained", "lost", "feasible"))
                },
            }
        )
    finish(
        out,
        part,
        sealed,
        {
            "coverage.csv": summarize([r["paths"] for _, r in rows]),
            "changes.csv": stats,
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "pred",
        "beam",
        "paired",
        "refs",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
