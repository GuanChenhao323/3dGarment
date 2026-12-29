"""Choose a raw drawing using its T1 cut test alone."""

import argparse
from pathlib import Path

from guard_cut_geometry import failures
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_corner_requests as draw
from sewable.gen.stitch_program import compact

STUDY = "corner_select"
SPEC = Path("docs/cut-before-solving.md")
RECEIPT = "cecc8831618358226f25a155282b5792ca4347045bb835f897cb9e4bf1a2d453"
CANDIDATES = (
    "late_image",
    "signal_image",
    "coupled_image",
    "coupled_mode",
    "coupled_equal",
)
store = draw.store


def select(i, items, sig):
    (row,) = items
    checks = {}
    selected = {}
    for arm in CANDIDATES:
        policy = draw.ARMS[arm][2]
        fallback = "free_" + policy
        key = row["owners"][arm]
        item = row["drawings"][key]
        default = row["drawings"][row["owners"][fallback]]
        if item["drawing"]["status"] != "ok":
            selected[arm] = arm
            continue
        if (
            item["rules"][policy] != default["rules"][policy]
            or item["drawing"]["geometry"]["stitches"]
            != default["drawing"]["geometry"]["stitches"]
        ):
            raise ValueError("Different request or stitch")
        if key not in checks:
            p = parse_output(compact(item["drawing"]["geometry"]), "geometry")[0]
            checks[key] = bool(failures(p))
        selected[arm] = fallback if checks[key] else arm
    return {"selected": selected, "checks": checks}


def run(root, full, published):
    if read(root / draw.STUDY / "protocol.json")["code"] != digest(Path(draw.__file__)):
        raise ValueError("Drawing drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {draw.STUDY: RECEIPT},
        "helpers": signature(("guard_cut_geometry", "score_stitch_program")),
    }
    store.stage(root, STUDY, tag, full, published, select)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
