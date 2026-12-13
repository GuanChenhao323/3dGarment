"""Exploratory stratification of verification gains and shortlist changes. No refitting."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

ROOTS = (
    "measure_closure_motion",
    "grade_geometry_controls",
    "grade_structural_closure",
    "grade_connected_comparison",
    "draw_connected_comparison",
)
MEASURES = (
    "verified",
    "t2",
    "exact_verified",
    "complete",
    "nonmodal_hit",
    "pinned_over",
    "donor",
    "iou_ppm",
    "f1_ppm",
)


def graph(ref):
    return contour_key(*structure(json.loads(ref["geometry_text"])))


def compare(seq):
    motion, base, rules, grade, draw = seq
    eq, sep = [base["scores"][k] for k in ("equal", "separate")]
    if any(rules["scores"][k] != base["scores"][k] for k in ("equal", "separate")):
        raise ValueError("Changed decisions")
    if any(
        sep[k] != v for k, v in grade["stats"]["native_plain"].items() if k != "exact"
    ):
        raise ValueError("Different baseline")
    code = ("neither", "gained", "lost", "both")[2 * eq["verified"] + sep["verified"]]
    if (
        motion["code"] != code
        or not motion["unseen"] == base["unseen"] == grade["unseen"]
    ):
        raise ValueError("Unpaired outcomes")
    delta = motion["motion"].get("equal_separate", {})
    small = bool(delta) and delta["coordinate"] <= 10.00001
    policies = {
        "equal": eq,
        "separate": sep,
        "small": sep if small else eq,
        **{m: rules["scores"][m] for m in ("local", "backoff", "separate_fixed")},
    }
    pool = {}
    for m, v in grade["stats"].items():
        baseline = m.split("_")[0] + "_plain"
        pool[m] = {
            "changed": int(draw["owners"][m] != draw["owners"][baseline]),
            **{
                k: v[k]
                for k in (
                    "valid",
                    "complete",
                    "verified",
                    "exact",
                    "t2",
                    "iou_ppm",
                    "f1_ppm",
                )
            },
        }
    return {
        "code": code,
        "unseen": grade["unseen"],
        "small": small,
        "valid": eq["valid"],
        "scores": {m: {k: w[k] for k in MEASURES} for m, w in policies.items()},
        "pool": pool,
    }


def report(rows):
    populations = [("all", rows), ("unseen", [r for r in rows if r["unseen"]])]
    for name in ("gained", "lost", "both", "neither"):
        populations.append((name, [r for r in rows if r["code"] == name]))
    for tag, keep in (("small", True), ("large", False)):
        populations.append(
            (tag, [r for r in rows if r["valid"] and r["small"] == keep])
        )
    effects = []

    def summary(z):
        return {
            k: round(sum(x[k] for x in z) / len(z))
            if k.endswith("_ppm")
            else sum(x[k] for x in z)
            for k in z[0]
        }

    for tag, g in populations:
        if not g:
            continue
        counts = Counter(r["graph"] for r in g)
        for m in g[0]["scores"]:
            gained = [
                r
                for r in g
                if r["scores"][m]["verified"] and not r["scores"]["equal"]["verified"]
            ]
            lost = [
                r
                for r in g
                if not r["scores"][m]["verified"] and r["scores"]["equal"]["verified"]
            ]
            changes = Counter(r["graph"] for r in gained)
            changes.subtract(r["graph"] for r in lost)
            effects.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(g),
                    "graphs": len(counts),
                    "largest": max(counts.values()),
                    "gain": len(gained),
                    "loss": len(lost),
                    "gain_graphs": len({r["graph"] for r in gained}),
                    "min_without_graph": len(gained)
                    - len(lost)
                    - max(changes[k] for k in counts),
                    **summary([r["scores"][m] for r in g]),
                }
            )
    selection = []
    for tag in ("drawn", "rejected"):
        g = [r for r in rows if bool(r["valid"]) == (tag == "drawn")]
        if g:
            for m in g[0]["pool"]:
                selection.append(
                    {
                        "support": tag,
                        "method": m,
                        "n": len(g),
                        **summary([r["pool"][m] for r in g]),
                    }
                )
    return {"moves.csv": effects, "composition.csv": selection}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["inputs"][2] != hashes[1]
        or meta[2]["inputs"][3] != hashes[1]
        or meta[3]["inputs"][4] != hashes[4]
        or any(meta[j]["refs"] != digest(refs) for j in (1, 2, 3))
        or meta[4]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Unpaired archives")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature((*ROOTS, "score_coupled_images", "stitch_topology")),
            "refs": digest(refs),
            "inputs": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_closure_gains")[1]
    rows = []
    files = {}
    graphs = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [h[f] for h in locks]
        seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
        if (
            seq[0]["input"][2] != hh[1]
            or seq[2]["input"][3] != hh[1]
            or seq[3]["input"][4] != hh[4]
            or seq[4]["input"][3] != seq[0]["input"][1]
        ):
            raise ValueError("Changed ranking or source")
        row = {
            "rank": i,
            "input": hh,
            "source": stamp,
            "graph": graphs.setdefault(graph(ref), len(graphs)),
            **compare(seq),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Pilot drift")
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
