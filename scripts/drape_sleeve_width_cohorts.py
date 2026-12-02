"""Follow file-emitted sleeve decisions to paired native drapes across the eight registered garments."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_transverse_sleeve_decisions import specification_key
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from receive_sleeve_width import receive
from resolve_plain_sleeve_reach import table
from run_paired_drape import compute
from score_released_routed_seams import curve_distance


def deform(spec, outcome, res, out):
    if outcome.get("failure"):
        return {}, {"failure": outcome["failure"]}
    cloth = outcome["drape"]
    final = Path(cloth["final_mesh"])
    with TemporaryDirectory(dir=out) as tmp:
        curves = read_seams(read(spec), final, res, Path(tmp))
    return curves, {
        key: cloth[key]
        for key in ("static", "body_collisions", "self_collisions", "frame")
    }


def design(a, group, gid, rank, views, rows, res):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    dest = a.output / group / str(rank)
    dest.mkdir(exist_ok=True, parents=True)
    name = sid + "_specification.json"
    sources = {k: a.root / "references" / sid / k / name for k in ("plain", "gather")}
    curves = {}
    status = {}
    for kind, src in sources.items():
        for i in (0, 1):
            meta = read(src.parent / str(i) / "result.json")
            stamp = meta["protocol"]
            if (
                stamp["id"],
                stamp["repeat"],
                stamp["spec_sha256"],
                stamp["config_sha256"],
            ) != (gid, i, digest(src), digest(a.config)):
                raise ValueError("Mismatched reference simulation")
            if (
                digest(Path(meta["drape"]["final_mesh"]))
                != views[kind + str(i)]["mesh"]
            ):
                raise ValueError("Reference surface changed")
            curves[kind, i], status[kind, i] = deform(src, meta, res, dest)
    if len(rows) != 4 or any(float(r["truth"]) != float(r["choice"]) for r in rows):
        raise ValueError("Changed binary decisions")
    with TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp) / name
        observed = next(r for r in rows if r["truth"] == "1.0" and r["repeat"] == "0")
        decision = receive(
            sources["gather"], path, arm, float(observed["measured_mm"]), a.config
        )
        if decision["choice"] != 1.0:
            raise ValueError("Independent receiver changed action")
        cut = read(path)
    kinds = ["bounded"]
    if group == "replication" and rank == 1:
        kinds.append("unbounded")
    for kind in kinds:
        base = dest / kind
        base.mkdir(exist_ok=True)
        path = base / name
        if kind == "unbounded":
            with TemporaryDirectory(dir=dest) as tmp:
                unbounded = Path(tmp) / name
                edit_file(sources["gather"], unbounded, arm, 1.0, absolute=True)
                record_json(path, read(unbounded))
        else:
            record_json(path, cut)
        reuse = group == "replication" and rank == 2
        if reuse and (
            gid != read(a.pilot / "protocol.json")["id"]
            or specification_key(read(path)) != specification_key(read(a.pilot / name))
        ):
            raise ValueError("Pilot and emitted cut differ")
        for i in (0, 1):
            case = base / str(i)
            if reuse:
                meta = read(a.pilot / str(i) / "result.json")
            elif (case / "result.json").is_file():
                meta = read(case / "result.json")
            else:
                meta = compute(path, None, case, a)
                record_json(case / "result.json", meta)
            curves[kind, i], status[kind, i] = deform(path, meta, res, dest)
    records = []
    for truth in ("plain", "gather"):
        for i in (0, 1):
            ref = curves[truth, 1 - i]
            for action in ("gather", *kinds, "plain"):
                src = curves[action, i]
                delta = (
                    {k: float(curve_distance(src[k], ref[k])) for k in sorted(ref)}
                    if ref and src
                    else {}
                )
                obs = dict(
                    group=group,
                    rank=rank,
                    truth=truth,
                    repeat=i,
                    action=action,
                    selected=int(
                        action == ("bounded" if truth == "plain" else "gather")
                    ),
                    mean_cap_mm=float(np.mean(list(delta.values()))) if delta else None,
                    worst_cap_mm=max(delta.values()) if delta else None,
                    **status[action, i],
                    **{"target_" + k: v for k, v in status[truth, 1 - i].items()},
                    **delta,
                )
                records.append(obs)
    record_json(dest / "summary.json", records)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "dataset",
        "config",
        "texture",
        "system_dir",
        "decisions",
        "remaining",
        "pilot",
        "output",
    ):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.idle_card = True
    views = read(a.root / "images/summary.json")
    p0 = read(a.root / "field_interior_replay/protocol.json")
    p1 = read(a.root / "midpoint_replication/fields/protocol.json")
    for reg in (p0, p1):
        if [reg[k] for k in ("config", "texture", "images")] != [
            digest(path)
            for path in (a.config, a.texture, a.root / "images/summary.json")
        ]:
            raise ValueError("Changed paired library")
    remain = sorted(set(views) - set(p0["cases"]) - set(p1["cases"]))
    if len(remain) != 4 or len(p1["cases"]) != 4 or set(p0["cases"]) & set(p1["cases"]):
        raise ValueError("Incomplete or overlapping cohorts")
    a.output.mkdir(exist_ok=True, parents=True)
    record_json(
        a.output / "protocol.json",
        dict(
            cases=[p1["cases"], remain],
            config=digest(a.config),
            texture=digest(a.texture),
            system=digest(a.system_dir / "system.json"),
            decisions=[digest(a.decisions), digest(a.remaining)],
            pilot=digest(a.pilot / "protocol.json"),
            code=digest(Path(__file__)),
            native=digest(Path(__file__).with_name("simulate_garmentcode_control.py")),
        ),
    )
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    records = []
    for group, ids, path in (
        ("replication", p1["cases"], a.decisions),
        ("remaining", remain, a.remaining),
    ):
        rows = [
            r
            for r in table(path)
            if r["source"] == "geo_surface" and r["decoder"] == "binary"
        ]
        for rank, gid in enumerate(ids, 1):
            records.extend(
                design(
                    a,
                    group,
                    gid,
                    rank,
                    views[gid]["renders"],
                    [r for r in rows if int(r["rank"]) == rank],
                    res,
                )
            )
    record_json(a.output / "summary.json", records)
