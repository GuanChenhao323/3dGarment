"""Stress test centroid-aligned assignment under fixed-spacing changes of sample origin."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_paired_contour_prior import PRIOR, VERTICAL
from marginal_draw import seal
from paired_contour_prior import PAIRED, source
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import _geoms, _match_geoms
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

SOURCES = {
    "swap_assignment": "audit_interface_gains",
    "swap_transfer": "grade_interface_drawings",
    "swap_draw": "draw_interface_plans",
    "draw": "draw_conditional_links",
}
PHASES = ("zero", "quarter", "half", "three_quarters")


def shift(poly, n, phase):
    if n < 1 or not 0 <= phase < 1:
        raise ValueError("Wrong phase")
    p = np.vstack((poly, poly[0]))
    spans = np.linalg.norm(np.diff(p, axis=0), axis=1)
    length = float(spans.sum())
    if length < 1e-9:
        return poly[:1].copy()
    positions = np.r_[0.0, np.cumsum(spans)]
    t = np.linspace(0.0, length, n, endpoint=False) + phase * (length / n)
    return np.column_stack([np.interp(t, positions, x) for x in p.T])


def measure(pred, truth):
    gt, graph = truth
    left = _geoms(pred, 2.0, "centroid")
    right = _geoms(gt, 2.0, "centroid")
    if len(pred.stitches) != len(gt.stitches) or len(left) != len(right):
        raise ValueError("Graph mismatch")
    saved = {}
    results = []
    for j, tag in enumerate(PHASES):
        for panel in right:
            pts = shift(panel.poly, len(panel.samples), j / 4)
            if not j and not np.array_equal(pts, panel.samples):
                raise ValueError("Phase zero drift")
            panel.samples = pts
        assignment = _match_geoms(left, right, None)
        mapping = tuple(b for _, b, _ in assignment["pairs"])
        if len(set(mapping)) != len(left):
            raise ValueError("Wrong permutation")
        if mapping not in saved:
            _, info = intent_transfer(pred, gt, graph, matching=assignment)
            if info["n_declared"]:
                raise ValueError("Unexpected declarations")
            saved[mapping] = info["n_gt_match"]
        results.append(
            {
                "phase": tag,
                "order": list(mapping),
                "matched": saved[mapping],
                "complete": int(saved[mapping] == len(gt.stitches)),
            }
        )
    return results


def differences(seq, index):
    if [r["phase"] for r in seq] != list(PHASES):
        raise ValueError("Missing phase")
    b = seq[0]
    candidates = seq[1:] if index == 4 else [seq[index]]

    def changed(k):
        return int(any(r[k] != b[k] for r in candidates))

    # The union is a sensitivity diagnostic with no selected score.
    return {
        "panel_change": changed("order"),
        "count_change": changed("matched"),
        "gain": changed("complete") * (1 - b["complete"]),
        "loss": changed("complete") * b["complete"],
    }


def tables(rows):
    out = []
    for tag, n in (("all", 30), ("panel", 23), ("complete", 6), ("edge", 1)):
        g = [r for r in rows if r["reason"] and tag in ("all", r["reason"])]
        if len(g) != n:
            raise ValueError("Different support")
        for k in ("vertical", "reference"):
            for j, phase in enumerate((*PHASES, "any")):
                changes = [differences(r[k], j) for r in g]
                out.append(
                    {
                        "support": tag,
                        "input": k,
                        "phase": phase,
                        "n": n,
                        "base_complete": sum(r[k][0]["complete"] for r in g),
                        **{m: sum(x[m] for x in changes) for m in changes[0]},
                    }
                )
    return {"panel_phase.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if not (
        hashes["swap_assignment"] == PRIOR
        and hashes["swap_transfer"] == VERTICAL
        and digest(paired / "paired.json") == PAIRED
        and all(
            hashes[k] == src["swap_transfer"][0]["sources"][k]
            for k in ("swap_draw", "draw")
        )
    ):
        raise ValueError("Different run")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **src["swap_transfer"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "paired_contour_prior",
                    "grade_paired_contour_prior",
                )
            ),
        },
        "plan": digest(Path("docs/panel-phase.md")),
        "sources": hashes,
        "refs": digest(refs),
        "metrics": [
            digest(Path("sewable/eval") / name)
            for name in ("metrics.py", "sewability.py")
        ],
    }
    out = root / "phase_audit"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Stale measurements")
        print("Verified assignment sensitivity tables")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        r = {"rank": i, "input": sig, "reason": None}
        w = checked(root / "swap_assignment", src["swap_assignment"][1], i)
        if "gain" in w["tags"]:
            t, a, b = [
                checked(root / k, src[k][1], i)
                for k in ("swap_transfer", "swap_draw", "draw")
            ]
            if any(
                w["input"][k] != sig[k] for k in ("swap_transfer", "swap_draw", "draw")
            ):
                raise ValueError("Different assignment")
            entry = source(a, b)
            pred = parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
            gt = reference(truth[i - 1])
            r.update(
                reason=w["reason"],
                vertical=measure(pred, gt),
                reference=measure(gt[0], gt),
            )
            if any(
                r["vertical"][0][k] != t["scores"]["vertical"][k]
                for k in ("complete", "matched")
            ):
                raise ValueError("Did not reproduce original correspondence")
        rows.append(r)
        if i % 100 == 0:
            print("ranks", i, flush=True)
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    print("audited", sum(bool(r["reason"]) for r in rows))
    for v in t.values():
        print(render(v[:10]).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
