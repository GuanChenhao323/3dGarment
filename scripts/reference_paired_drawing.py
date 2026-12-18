"""Check the identical CPU assembly on all three reference drawings and track vertical support."""

import argparse
import json
from pathlib import Path

import numpy as np
from assemble_paired_strict import ARMS, session
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from grade_program_peers import study
from paired8_assembly import summarize
from paired_controls import references
from predict_stitch_program import digest, record_json
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig

RUN = "8779ea200c8e46c19d19e5c65097a8b27690dfc1041433921bb81009b0588c4a"


def profile(path, body):
    level = float(body.display_mesh()[0][:, 1].min())
    out = {"body_floor_um": round(1000 * level)}
    with np.load(path, allow_pickle=False) as f:
        history = f["history"]
        frames = list(f["frames"])
        states = {
            "start": f["start"],
            **{f"f{n}": history[frames.index(n)] for n in (40, 60, 120, 180)},
            "final": f["final"],
        }
        for k, x in states.items():
            out[k + "_top_um"] = round(1000 * float(x[:, 1].max()))
            out[k + "_mean_um"] = round(1000 * float(x[:, 1].mean()))
            out[k + "_nearest_um"] = round(1000 * float(body.sdf(x).min()))
        out["first_below"] = next(
            (
                int(n)
                for n, x in zip(frames, history, strict=True)
                if x[:, 1].max() < level
            ),
            -1,
        )
        out["below"] = int(states["final"][:, 1].max() < level)
    return out


def run(val, refs, draw, lookup, root, first, published):
    cases, _, _, _ = study(val, refs, draw, lookup)
    src = root / "edge_balance/paired_strict/assembly"
    meta, idx = inputs(src, "all", "assemble_paired_strict")
    if digest(src / "all/done.json") != RUN or any(
        digest(src / name) != h for name, h in idx.items()
    ):
        raise ValueError("Different assemblies")
    cfg = XPBDConfig.from_dict(meta["cfg"])
    if (cfg.backend, cfg.device, cfg.frame_cap) != ("warp", "cpu", 240):
        raise ValueError("Different runtime")
    body = procedural_body()
    ids = meta["selected"]
    targets = references([cases[i - 1] for i in ids], "val", refs)
    stamp = json.loads(
        compact(
            {
                "code": digest(Path(__file__)),
                "code_name": Path(__file__).name,
                "assemblies": RUN,
                "refs": digest(refs),
                "cfg": cfg.to_dict(),
                "helpers": {
                    **meta["helpers"],
                    **signature(("assemble_paired_strict",)),
                },
            }
        )
    )
    out = src.parent / "reference"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    if published or not first:
        prev, saved = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp or any(digest(out / k) != v for k, v in saved.items()):
            raise ValueError("Changed reference")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    scores = []
    traces = []
    files = {}
    for j, i in enumerate(ids[:1] if first else ids, 1):
        p = reference(targets[cases[i - 1]["garment_id"]])[0]
        name = f"pair{j}_reference"
        local, state = session(out / name, p, cfg, body, published)
        files.update({name + "/" + k: v for k, v in local.items()})
        scores.append({"pair": j, **summarize("reference", state)})
        for arm in (*ARMS, "reference"):
            for drawing in ("original",) if arm == "reference" else ("raw", "selected"):
                folder = (
                    out / name
                    if arm == "reference"
                    else src / f"pair{j}_{arm}_{drawing}"
                )
                if arm == "reference" and state is None:
                    continue
                traces.append(
                    {
                        "pair": j,
                        "arm": arm,
                        "drawing": drawing,
                        **profile(folder / "pattern.npz", body),
                    }
                )
        print("checked", j, flush=True)
    t = {"paired_drawing_reference.csv": scores, "paired_drawing_support.csv": traces}
    if published:
        if any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed tables")
        print("Verified reference and support")
    else:
        finish(out, "first" if first else "all", files, {} if first else t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
