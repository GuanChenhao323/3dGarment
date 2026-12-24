"""Execute a decoded paired-model output on CPU. Optional reference grading runs last."""

import argparse
import copy
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import score_stitch_program as score
from solve_local_seam_graph import residual, solve_local

from sewable.core.pattern import Pattern
from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact, decode


def unpack(text, arm):
    p, predicted, reason = score.parse_output(text, arm)
    if arm == "program" and predicted is None:
        raise ValueError(f"Rejected instructions: {reason}")
    geometry, _ = decode(text, arm)
    if json.loads(geometry)["meta"].get("units") != "mm":
        raise ValueError("Explicit millimetre units required")
    return p, predicted, geometry


def project(text, arm="program"):
    p, predicted, geometry = unpack(text, arm)
    keys = sorted(score.pair(s.a, s.b) for s in p.stitches)
    methods = {"equal": [["seam_equal", *key] for key in keys]}
    if predicted is not None:
        methods["predicted"] = predicted
    files = {"raw.pattern.json": p.to_json()}
    report = {}
    for method, ops in methods.items():
        out = solve_local(p, ops)
        motion = max(
            float(np.abs(panel.vertices - p.panels[name].vertices).sum(axis=1).max())
            for name, panel in out.panels.items()
        )
        if (
            not motion <= 10.00001
            or out.to_json()["stitches"] != files["raw.pattern.json"]["stitches"]
        ):
            raise ValueError("Excess motion or changed stitch list")
        # Annotate the already solved pattern. Never change its coordinates by
        # converting back through the integer geometry token vocabulary.
        annotated, graph, _ = text_to_pattern(
            compact({"constraints": ops, "quantities": []}), geometry_text=geometry
        )
        native = out.to_json()
        labelled = annotated.to_json()["stitches"]
        for blind, requested in zip(native["stitches"], labelled, strict=True):
            if any(blind[k] != requested[k] for k in ("a", "b", "flip")):
                raise ValueError("Annotation changed a sewing edge or its direction")
        native["stitches"] = labelled
        saved = Pattern.from_json(native)
        if len(graph.constraints) != len(keys) or graph.validate_against(saved):
            raise ValueError("Invalid constraint sidecar")
        files[f"{method}.pattern.json"] = native
        files[f"{method}.constraints.json"] = graph.to_json()
        seams = [
            {
                "operation": op,
                "before_mm": float(residual(p, op)),
                "after_mm": float(residual(out, op)),
                "exported_mm": float(residual(saved, op)),
            }
            for op in ops
        ]
        report[method] = {
            "max_l1_mm": motion,
            "seams": seams,
            "within_3mm": all(s["after_mm"] <= 3 for s in seams),
            "exported_within_3mm": all(s["exported_mm"] <= 3 for s in seams),
        }
    return files, report


def grade(text, arm, files, reference):
    # Independent scorer also runs the privileged diagnostic. Never expose its output.
    rows, trace = score.assess(1, arm, text, *reference)
    result = {}
    for row in rows:
        method = row["method"]
        if method == "declared":
            continue
        replay = trace["arms"][method]["pattern"]
        exported = copy.deepcopy(files[f"{method}.pattern.json"])
        # Scoring retains unlabelled stitches. Only the relation metadata differs.
        exported["stitches"] = files["raw.pattern.json"]["stitches"]
        if exported != replay:
            raise ValueError(f"Repeated projection differs for {method}")
        result[method] = {
            k: v for k, v in row.items() if k not in ("rank", "arm", "method")
        }
    return result


def execute(source, dest, reference=None, arm="program"):
    if dest.exists():
        raise FileExistsError(dest)
    text = source.read_text(encoding="utf8")
    files, requests = project(text, arm)
    report = {"arm": arm, "requests": requests}
    if reference is not None:
        ref = reference.read_text(encoding="utf8")
        unpack(ref, "program")
        geom, rels = decode(ref, "program")
        gt, graph, _ = text_to_pattern(rels, geometry_text=geom, provenance="harvested")
        report["reference"] = grade(text, arm, files, (gt, graph))
    files["report.json"] = report
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as staging:
        folder = Path(staging) / "export"
        folder.mkdir()
        for name, data in files.items():
            (folder / name).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
            )
        folder.rename(dest)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--arm", choices=["program", "geometry"], default="program")
    cli.add_argument("--reference", type=Path, help="Independent full stitch program")
    cli.add_argument("--out", required=True, type=Path, help="New output directory")
    args = cli.parse_args()
    result = execute(args.source, args.out, args.reference, args.arm)
    for method, data in result["requests"].items():
        print(method, "own seams within 3 mm", data["within_3mm"])
    for method, data in result.get("reference", {}).items():
        print(method, "reference T2", data["t2"], "strict", data["strict"])
