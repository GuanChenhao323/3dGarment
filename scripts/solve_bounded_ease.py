"""Seal reference-free directed interpolation on the two completed-pair arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bounded_ease import guarded
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from metric_policy_factorial import restrict
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def project(z, codes):
    draft = z["free"]
    zero = z["solutions"]["program"]
    if restrict(codes) != z["plans"]["program"]:
        raise ValueError("Changed base")
    full = (
        solve(draft, {"program": codes})["program"]
        if restrict(codes) != codes
        else zero
    )
    results = {"full": full, "zero": zero}
    log = {}
    for key in ("global", "panel"):
        if full["status"] != "ok" or zero["status"] != "ok":
            results[key] = zero if zero["status"] != "ok" else full
        elif full == zero:
            results[key] = zero
        else:
            p = parse_output(compact(draft["geometry"]), "geometry")[0]
            ops = expand(draft["geometry"], codes)
            step, log[key] = guarded(p, ops, zero["step"], full["step"], key == "panel")
            results[key] = {"status": "ok", "step": step}
    return {"solutions": results, "trace": log}


def worker(task):
    f, meta, p, d = task
    if not f.exists():
        out = {m: project(d["entries"][d["owners"][m]], p["pair"][m]) for m in ARMS}
        record_json(f, {**meta, "arms": out})
    if any(read(f)[k] != v for k, v in meta.items()):
        raise ValueError("Stale solve")
    return f.name, digest(f)


def run(pred, draw, out, first, workers):
    part = "first" if first else "all"
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
    dm, df = inputs(draw, part, "draw_completed_pairs")
    if not out.resolve().is_relative_to(Path.home().resolve()) or dm["pred"] != digest(
        pred / "all/done.json"
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **dm["helpers"],
                **signature(
                    (
                        "predict_completed_pairs",
                        "draw_completed_pairs",
                        "bounded_ease",
                        "predict_receiver",
                        "free_boundary_lengths",
                        "shared_lengths",
                    )
                ),
            },
            "draw": digest(draw / "protocol.json"),
            "pred": dm["pred"],
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        p = checked(pred, pf, i)
        d = checked(draw, df, i)
        if d["input"] != pf[f.name]:
            raise ValueError("Changed prediction")
        tasks.append(
            (f, {"source": stamp, "rank": i, "input": [pf[f.name], df[f.name]]}, p, d)
        )
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, v in pool.map(worker, tasks):
            files[k] = v
            if len(files) % 50 == 0:
                print(len(files), flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "draw", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
