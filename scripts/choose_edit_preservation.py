"""Choose preservation before accessing any independent grades."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from locked_edge_response import ARMS
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

LOCK = "8afcaa5bb74b2526fa3be89cd6dbf798a808d636932199fd6c926f4af87b5a4e"
SPEC = Path("docs/response-preservation.md")


def preserve(p, t):
    values = [float(residual(p, t["ops"][k])) for k in ("lookup", "model")]
    return {"index": t["index"], "errors": values, "keep": min(values) <= 3.0}


def run(val, root, first, replay):
    _, texts, seal = answers(val.parent / "paired", val, False)
    src = root / "locked_responses"
    meta, indices = inputs(src, "all", "locked_edge_response")
    if seal != DEVELOPMENT or digest(src / "all/done.json") != LOCK:
        raise ValueError("Not the original inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "input": LOCK,
        "plan": digest(SPEC),
        "helpers": {
            **meta["helpers"],
            **signature(("locked_edge_response", "repair_rectangular_panels")),
        },
    }

    def one(i, name):
        r = checked(src, indices, i)
        result = {"input": indices[name]}
        for k in ARMS:
            trials = r[k]["trials"]
            p = parse_output(texts[k][i - 1], k)[0] if trials else None
            result[k] = [preserve(p, t) for t in trials]
        return result

    out = root / "edit_preserve"
    if not replay:
        archive(out, stamp, first, one)
    part = "first" if first else "all"
    s, index = inputs(out, part, Path(__file__).stem)
    if s != stamp:
        raise ValueError("Changed selection")
    if first or replay:
        for i in range(1, 9 if first else 501):
            if checked(out, index, i) != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **one(i, f"case_{i:03d}.json"),
            }:
                raise ValueError("Prediction drift")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "root"):
        p.add_argument(k, type=Path)
    m = p.add_mutually_exclusive_group()
    for k in ("first", "replay"):
        m.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
