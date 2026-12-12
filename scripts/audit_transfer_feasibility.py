"""Reuse the reference and joint feasibility tests on projected-feature drawings."""

import argparse
from pathlib import Path

from audit_direct_feasibility import analyze, summarize
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from summarize_visual_mates import write
from transfer_gather_mode import predictions
from transfer_vertex import METHODS


def case(src, graded, m):
    stats = graded["checks"][m]
    if src[m]["drawing"]["status"] != "ok":
        if stats["raw"]["valid"] or stats["program"]["verified"]:
            raise ValueError("Rejected input credited")
        return {"complete": 0, "verified": 0, "family": "rejected", "proof": {}}
    return analyze(
        src[m], src["rules"], {"direct": stats, "proof": {"direct": graded["proof"][m]}}
    )


def run(pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, files = predictions(pred)
    cfg, gf = inputs(grade, "all", "grade_transfer_vertex")
    if (
        cfg["input"] != digest(pred / "protocol.json")
        or len(gf) != 503
        or any(digest(Path("sewable/eval") / k) != v for k, v in cfg["checks"].items())
    ):
        raise ValueError("Stale grades")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_direct_feasibility",
                    "transfer_gather_mode",
                    "compare_vertex_transfer",
                    "audit_gather_conflicts",
                    "direct_gather_mode",
                    "draw_port_stream",
                    "probe_free_boundary",
                    "minimum_seam_radius",
                    "free_boundary_lengths",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
            "grade": digest(grade / "all/done.json"),
            "pred": digest(pred / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = {m: [] for m in METHODS}
    seals = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        src = checked(pred, files, i)
        graded = checked(grade, gf, i)
        if graded["input"] != files[name]:
            raise ValueError("Changed drawing")
        path = out / name
        if not path.exists():
            record_json(
                path,
                {
                    "source": stamp,
                    "rank": i,
                    **{m: case(src, graded, m) for m in METHODS},
                },
            )
        r = read(path)
        if r["source"] != stamp or r["rank"] != i:
            raise ValueError("Wrong cache")
        for m in METHODS:
            del r[m]["proof"]
            rows[m].append({"rank": i, "unseen": graded["unseen"], **r[m]})
        seals[name] = digest(path)
        if i % 100 == 0:
            print(i, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    table = [{"drawing": m, **v} for m in METHODS for v in summarize(rows[m])]
    write(folder / "summary.csv", table)
    record_json(
        folder / "done.json",
        {"source": stamp, "files": seals, "summary": digest(folder / "summary.csv")},
    )
    print("complete", len(seals), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
