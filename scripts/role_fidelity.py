"""Post hoc decomposition of zero-imputed fidelity scores for the shared outlines."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from summarize_visual_mates import interval

SEAL = "0deea36ece1ffe9f7dc5a8ad1679efad01c4ed419ae8fc0ff3b62cf8997f0849"


def decompose(rows, control):
    pairs = [(r["program"], r[control]) for r in rows]
    both = np.array([a["valid"] and b["valid"] for a, b in pairs], bool)
    if not both.any():
        raise ValueError("No common outputs")
    result = []
    for metric in ("iou_ppm", "f1_ppm"):
        val = np.array([[u[metric] for u in p] for p in pairs])
        if any(not u["valid"] and u[metric] != 0 for p in pairs for u in p):
            raise ValueError("Imputation drift")
        delta = val[:, 0] - val[:, 1]
        avg, lo, hi = interval(delta[both, None] / 1e6)[0]
        common = int(delta[both].sum())
        other = int(delta[~both].sum())
        if common + other != int(delta.sum()):
            raise ValueError("Changed denominator")
        result.append(
            {
                "control": control,
                "metric": metric,
                "n": len(pairs),
                "common": int(both.sum()),
                "program_only": sum(
                    int(a["valid"] and not b["valid"]) for a, b in pairs
                ),
                "control_only": sum(
                    int(b["valid"] and not a["valid"]) for a, b in pairs
                ),
                "common_sum": common,
                "other_sum": other,
                "total_sum": common + other,
                "paired_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
            }
        )
    return result


def run(root, published):
    private(root)
    p = root / "role_execution"
    _, idx = inputs(p, "all", "verify_role_draw")
    if digest(p / "all/done.json") != SEAL:
        raise ValueError("Different study")
    rows = [checked(p, idx, i)["scores"] for i in range(1, 501)]
    out = root / "role_fidelity"
    out.mkdir(exist_ok=True)
    data = render(
        [
            r
            for m in ("separate", "mode", "measured", "equal", "shift")
            for r in decompose(rows, m)
        ]
    )
    path = out / "role_fidelity_parts.csv"
    if not published and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data or (
        published and (Path("reports") / path.name).read_bytes() != data
    ):
        raise ValueError("Changed report")
    record_json(
        out / "done.json",
        {"source": SEAL, "code": digest(Path(__file__)), "table": digest(path)},
    )
    print(digest(path), digest(out / "done.json"))
    print(data.decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
