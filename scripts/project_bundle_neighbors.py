"""Execute sealed bundle requests on each original Free drawing, without references."""

import argparse
from pathlib import Path

from bundle_neighbors import ARMS
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from draw_typed_construction import TYPED
from grade_bundle_neighbors import PRED
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from redraw_drafts import DRAW
from seam_fragments import signature
from transfer_typed_links import transfer

SOURCES = {
    "bundle_neighbors": "bundle_neighbors",
    "typed_transfer": "transfer_typed_links",
    "draw": "draw_conditional_links",
}


def run(root, first):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    if list(h.values()) != [PRED, TYPED, DRAW]:
        raise ValueError("Wrong plans")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/bundle-projection.md")),
        "helpers": {
            **src["typed_transfer"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_bundle_neighbors",
                    "predict_receiver",
                    "free_boundary_lengths",
                    "run_free_boundary",
                    "marginal_draw",
                    "draw_typed_construction",
                    "redraw_drafts",
                )
            ),
        },
    }
    rows = []
    count = 0
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        b, t, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            b["input"]["typed_transfer"] == sig["typed_transfer"]
            and b["input"]["draw"] == t["input"]["draw"] == sig["draw"]
            and set(b["rules"]) == set(ARMS)
            and b["rules"]["typed"] == t["rules"]["typed"]
        ):
            raise ValueError("Different drawing")
        drawing = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]
        output = transfer(drawing, t, b["rules"])
        if output["solutions"]["typed"] != t["solutions"]["typed"]:
            raise ValueError("Baseline solution drift")
        rows.append({"rank": i, "input": sig, **output})
        count += output["computed"]
        if i % 25 == 0:
            print("projected", i, count, flush=True)
    seal(root / "bundle_projected", stamp, rows, first)
    print("new", count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
