"""Grade feature pooling on the same generated drawings as the scalar comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_gather_peers import grade_one, summarize
from grade_stitch_vertex import sealed
from predict_inverse_gather import prior
from predict_peer_features import helpers
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature


def affinity_matches(src, original, small):
    if src["base"] != original["base"]:
        raise ValueError("Unpaired drawing")
    if not small and src["graph"] != original["graph"]:
        raise ValueError("Changed peer matrix")
    if src["graph"] and set(src["shifted"]) != set(src["rules"]):
        raise ValueError("Missing control")


def run(paired, refs, base, baseline, original, pred, out, first, workers, through):
    part = "first" if first else "all"
    n = 8 if first else 500
    bm, bf = prior(base)
    gm, gf = inputs(baseline, "all", "grade_receiver")
    om, of = inputs(original, "all", "predict_gather_peers")
    pm = read(pred / "protocol.json")
    if through:
        if first or not 8 <= through <= 500:
            raise ValueError("Invalid prefix")
        n = through
        pf = {
            f"case_{i:03d}.json": digest(pred / f"case_{i:03d}.json")
            for i in range(1, n + 1)
        }
    else:
        pf = sealed(pred, part)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (pm["small"] and not first)
        or (not pm["small"] and pm["graph"] != om["fit"])
        or om["base"] != pm["base"]
        or pm["helpers"] != helpers()
        or pm["code"] != digest(Path(__file__).with_name("predict_peer_features.py"))
        or not bm["paired"] == pm["paired"] == digest(paired / "paired.json")
        or len(pf) != n
        or gm["refs"] != digest(refs)
        or gm["input"] != digest(base / "protocol.json")
        or not read(baseline / "input_all.json")["input"]
        == pm["base"]
        == digest(base / "all/done.json")
        or any(digest(Path("sewable/eval") / k) != h for k, h in gm["checks"].items())
    ):
        raise ValueError("Unpaired files")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "predict_peer_features",
                        "grade_receiver",
                        "grade_gather_peers",
                        "train_peer_features",
                        "audit_direct_feasibility",
                        "audit_gather_conflicts",
                        "free_boundary_lengths",
                        "train_gather_peers",
                        "grade_inverse_gather",
                        "grade_port_stream",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "pred": digest(pred / "protocol.json"),
            "original": digest(original / "all/done.json"),
            "baseline": digest(baseline / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    if not through:
        record_json(
            out / f"input_{part}.json",
            {"source": stamp, "input": digest(pred / part / "done.json")},
        )
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        src = checked(pred, pf, i)
        affinity_matches(src, checked(original, of, i), pm["small"])
        old = checked(baseline, gf, i)
        if not src["base"] == old["input"] == bf[f.name]:
            raise ValueError("Changed input drawing")
        tasks.append(
            (
                ref,
                checked(base, bf, i),
                old,
                src,
                f,
                {
                    "rank": i,
                    "source": stamp,
                    "input": pf[f.name],
                    "unseen": old["unseen"],
                },
            )
        )
    files = {}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, name, h) in enumerate(pool.map(grade_one, tasks), 1):
            files[name] = h
            rows.append(row)
            if i % 50 == 0:
                print(i, flush=True)
    if len(files) != n:
        raise ValueError("Lost designs")
    if not through:
        finish(out, part, files, summarize(rows))
    else:
        print("cached", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "baseline", "original", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    ap.add_argument("--through", type=int, default=0)
    run(**vars(ap.parse_args()))
