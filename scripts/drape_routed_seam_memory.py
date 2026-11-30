"""Compare the same CAD actions on a clothed body, with independent native repeats."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from export_repair_spec import native_edges
from infer_shared_construction_factors import oriented_lengths
from native_routing_edits import apply_moves, test_receipt
from prepare_recovered_drapes import record_json
from rank_endpoint_history import rank_repairs
from run_paired_drape import compute
from sewable.gen.schema import text_to_pattern
from test_frozen_seam_memory import evaluate_view, parsed, read_view, sha, write_records
from trace_draped_seams import directed, extract_curves


def run(args):
    protocol = json.loads((args.assembly / "protocol.json").read_text())
    ids = protocol["ids"][:2]
    if args.case_number:
        ids = [ids[args.case_number - 1]]
    cm, cp = read_view(args.root / "pred_clean", 128)
    dm, dp = read_view(args.root / "pred_sparse", 128)
    if protocol["predictions"] != [sha(args.root / d / "raw.jsonl") for d in ("pred_clean", "pred_sparse")]:
        raise ValueError("Different assembly input")
    if cm["ids"] != dm["ids"]:
        raise ValueError("Mismatched roster")
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    record_json(args.out / "protocol.json", dict(assembly=sha(args.assembly / "protocol.json"),
                ids=ids, source=sha(Path(__file__)), system=sha(args.system_dir / "system.json"),
                controls=sha(args.reuse_controls / "protocol.json") if args.reuse_controls else None))
    with Path(cm["records"]).open() as clean, Path(dm["records"]).open() as sparse:
        for i, rid in enumerate(cm["ids"]):
            cr, dr = json.loads(next(clean)), json.loads(next(sparse))
            if rid != cr["id"] or rid != dr["id"]:
                raise ValueError("Changed paired input")
            if rid not in ids:
                continue
            batch, body, sid = rid.split(":")[0].split("__")
            folder = args.dataset / batch / body / sid
            spec = folder / (sid + "_specification.json")
            config = folder.parent / ("dataset_properties_" + body + ".yaml")
            args.config = config
            assembly = json.loads((args.assembly / f"position_{i+1}.json").read_text())
            if sha(spec) != assembly["original"] or sha(config) != assembly["config"]:
                raise ValueError("Changed native reference or material")
            native = json.loads(spec.read_text())
            release = folder / (sid + "_sim.ply")
            history = write_records(oriented_lengths(json.loads(cr["geometry_text"])), parsed(cp[i]))
            arms = evaluate_view(oriented_lengths(json.loads(dr["geometry_text"])), parsed(dp[i]), history)
            incoming = text_to_pattern(dp[i]["text"], geometry_text=dr["geometry_text"])[0]
            patterns = rank_repairs(incoming, arms, history)
            patterns.update(raw=incoming, clean=text_to_pattern(cp[i]["text"], geometry_text=cr["geometry_text"])[0])
            retain_native = protocol.get("retain_native", False)
            receipt = test_receipt(native, cr, dr) if retain_native else None
            case = args.out / str(i+1)
            case.mkdir(exist_ok=True)
            cached, curves, scores = {}, {}, {}
            for arm in ("native", "native_repeat", "clean", "raw", "fixed", "four_guarded", "current_labels", "all_marks"):
                path = spec
                if arm in patterns:
                    if retain_native:
                        native_variant = native if arm == "clean" else apply_moves(receipt, incoming, patterns[arm])[0]
                    else:
                        native_variant, _ = native_edges(native, patterns[arm])
                    dest = case / "specs" / arm
                    dest.mkdir(exist_ok=True, parents=True)
                    path = dest / spec.name
                    encoded = json.dumps(native_variant).encode()
                    if path.exists() and path.read_bytes() != encoded:
                        raise ValueError("Changed submitted specification")
                    if not path.exists():
                        path.write_bytes(encoded)
                    if sha(path) != assembly["arms"][arm]["spec_sha256"]:
                        raise ValueError("Action differs from the 3D assembly")
                identity = sha(path)
                if arm not in ("native", "native_repeat") and identity in cached:
                    run_record = cached[identity]
                else:
                    output = case / arm
                    output.mkdir(exist_ok=True)
                    stamp = output / "input.json"
                    inputs = dict(spec=identity, config=sha(config), release=sha(release))
                    record_json(stamp, inputs)
                    if args.reuse_controls and arm in ("native", "native_repeat"):
                        prior = args.reuse_controls / str(i+1) / arm
                        old_protocol = json.loads((args.reuse_controls / "protocol.json").read_text())
                        if (json.loads((prior / "input.json").read_text()) != inputs
                                or old_protocol["system"] != sha(args.system_dir / "system.json")):
                            raise ValueError("Requested control is from a different experiment")
                        run_record = json.loads((prior / "result.json").read_text())
                        if not Path(run_record["drape"]["final_mesh"]).is_file():
                            raise ValueError("The matched control mesh is unavailable")
                    else:
                        run_record = compute(path, release, output, args)
                    record_json(output / "result.json", run_record)
                    cached[identity] = run_record
                data = run_record.get("drape", {})
                distances = run_record.get("distance", {})
                scores[arm] = dict(position=i+1, arm=arm, static=data.get("static"),
                    body=data.get("body_collisions"), self_intersections=data.get("self_collisions"),
                    release_surface_mm=(sum(distances[k]["mean_mm"] for k in
                        ("candidate_to_reference", "reference_to_candidate")) / 2 if distances else ""),
                    failure=run_record.get("failure", ""))
                curves[arm] = extract_curves(Path(data["final_mesh"]).parent, sid) if data else {}
                print(i+1, arm, scores[arm], flush=True)
            common = set(assembly["stitches"]).intersection(*(v.keys() for v in curves.values()))
            for arm, row in scores.items():
                local = []
                for j in common:
                    x, y = curves[arm][j], curves["native"][j]
                    local.append((directed(x, y)["mean_mm"] + directed(y, x)["mean_mm"]) / 2)
                row.update(flagged=len(assembly["stitches"]), matched=len(common),
                           local_curve_mm=float(np.mean(local)) if local else "")
                summary.append(row)
            record_json(case / "summary.json", scores)
            if rid == ids[-1]:
                break
    with (args.out / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "assembly", "out", "system-dir", "texture"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--case-number", type=int, choices=(1, 2))
    cli.add_argument("--reuse-controls", type=Path)
    run(cli.parse_args())
