"""Cold-start independent cuff placements against two independent edited target drapes."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_drape_surfaces import directed, read_surface
from prepare_recovered_drapes import record_json
from replicate_cuff_edit_placement import ORACLE_PARTS, case
from run_paired_drape import compute
from score_released_routed_seams import curve_distance
from test_frozen_seam_memory import sha
from trace_draped_seams import extract_curves

ARMS = ("repeat", "fixed", "gap_only", "repair_gap")
REPLICATION_RANKS = (12, 16, 32, 41, 93, 101, 112, 122, 126)


def seams(spec):
    result = {}
    for i, stitch in enumerate(spec["pattern"]["stitches"]):
        names = {e["panel"] for e in stitch if isinstance(e, dict)}
        for side in ("left", "right"):
            for half in ("f", "b"):
                band = f"sl_{side}_cuff_{half}"
                for kind, neighbor in (
                    ("upper", f"{side}_sleeve_{half}"),
                    ("lower", f"sl_{side}_cuff_skirt_{half}"),
                ):
                    if names == {band, neighbor}:
                        result[(side, half, kind)] = i
    if sum(k[2] == "upper" for k in result) != 4:
        raise ValueError("Unexpected sleeve seam topology")
    return result


def study(a, arms, multiplier, ranks):
    a.idle_card = True
    manifest = json.loads((a.fresh / "protocol.json").read_bytes())
    records = {}
    for arm in ("clean", "broad"):
        path = a.fresh / (arm + ".jsonl")
        if sha(path) != manifest["subsets"][arm]:
            raise ValueError("Different frozen input")
        with path.open() as f:
            records[arm] = {
                i: json.loads(line) for i, line in enumerate(f, 1) if i in ranks
            }
    for rank in ranks:
        cr, dr = (records[k][rank] for k in ("clean", "broad"))
        if cr["id"] != dr["id"] or cr["id"] != manifest["ids"][rank - 1]:
            raise ValueError("Different input order")
        batch, avatar, sid = cr["id"].split(":")[0].split("__")
        if avatar != "default_body":
            raise ValueError("Expected released default avatar")
        p = a.out / str(rank)
        p.mkdir(parents=True, exist_ok=True)
        a.config = (
            a.dataset / batch / avatar / ("dataset_properties_" + avatar + ".yaml")
        )
        specs = {}
        with TemporaryDirectory(dir=p) as tmp:
            setup = list(
                case(cr, dr, a.dataset, Path(tmp), arms, (multiplier,), specs.__setitem__)
            )
        for label in arms:
            if label not in specs:
                reasons = {r["failure"] for r in setup if r["arm"] == label}
                yield {
                    "rank": rank,
                    "arm": label,
                    "failure": " / ".join(sorted(reasons)),
                }
        methods = list(arms[1:])
        if a.mirror_replication or a.arm_factorial:
            for arm in arms[1:]:
                if arm in specs:
                    specs[arm + "_repeat"] = specs[arm]
                    methods.append(arm + "_repeat")
        yield from compare_drapes(a, p, rank, sid, specs, methods)


def compare_drapes(a, p, rank, sid, specs, methods):
    runs = {}
    for label in ("repeat", "repeat2", *methods):
        spec = specs.get("repeat" if label == "repeat2" else label)
        if spec is None:
            continue
        path = p / "inputs" / label / (sid + "_specification.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        record_json(path, spec)
        dest = p / label
        dest.mkdir(exist_ok=True)
        record_json(
            dest / "inputs.json",
            {
                "spec": sha(path),
                "config": sha(a.config),
                "texture": sha(a.texture),
                "system": sha(a.system_dir / "system.json"),
            },
        )
        sim = compute(path, None, dest, a)
        if sim.get("failure"):
            yield {"rank": rank, "arm": label, "failure": sim["failure"]}
            continue
        drape = sim["drape"]
        mesh = Path(drape["final_mesh"])
        lines = extract_curves(mesh.parent, sid)
        joins = seams(spec)
        runs[label] = (
            drape,
            read_surface(mesh, 10),
            {k: lines.get(i) for k, i in joins.items()},
        )
    for label, (drape, surface, lines) in runs.items():
        for ref in ("repeat", "repeat2"):
            if ref not in runs or ref == label:
                continue
            _, target, curves = runs[ref]
            if set(lines) != set(curves):
                raise ValueError("Cuff addresses changed")
            surf = (
                directed(surface, target, 4096, 323)["mean_mm"]
                + directed(target, surface, 4096, 324)["mean_mm"]
            ) / 2
            for k, curve in curves.items():
                found = curve is not None and lines[k] is not None
                yield {
                    "rank": rank,
                    "arm": label,
                    "reference": ref,
                    "side": k[0],
                    "half": k[1],
                    "seam": k[2],
                    "curve_mm": curve_distance(lines[k], curve) if found else "",
                    "surface_mm": surf,
                    "static": drape["static"],
                    "body_contacts": drape["body_collisions"],
                    "self_contacts": drape["self_collisions"],
                    "failure": "" if found else "untraced_seam",
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fresh", "dataset", "system_dir", "texture", "out"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mirror-study", action="store_true")
    mode.add_argument("--mirror-replication", action="store_true")
    mode.add_argument("--arm-factorial", action="store_true")
    a = parser.parse_args()
    mirror = a.mirror_study or a.mirror_replication
    arms = ("repeat", "interval", "interval_mirror") if mirror else ARMS
    multiplier = 0.925 if mirror else 0.9
    ranks = REPLICATION_RANKS if a.mirror_replication else (1, 3)
    if a.arm_factorial:
        arms = ("repeat", *ORACLE_PARTS)
        multiplier = 0.925
        ranks = (101, 112, 126)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "ranks": list(ranks),
            "candidate_repeats": 2 if a.mirror_replication or a.arm_factorial else 1,
            "multiplier": multiplier,
            "arms": list(arms),
            "source": sha(a.fresh / "protocol.json"),
            "script": sha(Path(__file__)),
        },
    )
    with (a.out / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            [
                "rank",
                "arm",
                "reference",
                "side",
                "half",
                "seam",
                "curve_mm",
                "surface_mm",
                "static",
                "body_contacts",
                "self_contacts",
                "failure",
            ],
        )
        writer.writeheader()
        for row in study(a, arms, multiplier, ranks):
            writer.writerow(row)
            stream.flush()
