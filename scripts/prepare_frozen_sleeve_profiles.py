"""Pair the frozen validation photo and prompt with three source geometries."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text
from transfer_sleeve_witnesses import cap_edges


def roster(a):
    rows = []
    if a.cohort == "eight":
        for block, name in (
            ("original", "field_interior_replay"),
            ("replication", "midpoint_replication/fields"),
        ):
            ids = read(a.root / name / "protocol.json")["cases"]
            rows.extend((block, i, gid) for i, gid in enumerate(ids, 1))
    else:
        banks = {}
        for file in ("cap_hem_sewn_holdout.csv", "cap_hem_sewn_original.csv"):
            for r in table(a.reports / file):
                if r["method"] == "none":
                    block, rank = r["block"], int(r["rank"])
                    if block not in banks:
                        banks[block] = read(
                            a.root / (block + "_prior128") / "registration.json"
                        )["cases"]
                    rows.append((block, rank, banks[block][rank - 1]))
    if len(rows) != (8 if a.cohort == "eight" else 43) or len(
        {r[2] for r in rows}
    ) != len(rows):
        raise ValueError("Unexpected roster or repeated design")
    return rows


def run(a):
    rows = roster(a)
    ids = {gid for _, _, gid in rows}
    src = {}
    with a.frozen.open() as f:
        for row in map(json.loads, f):
            gid = row["garment_id"]
            if gid in ids and row["task"] == "geo2con":
                if (
                    gid in src
                    or row["split"] != "val"
                    or row["meta"]["perturb_geometry"]
                    or row["compact_mirror"]
                ):
                    raise ValueError("Unexpected validation row")
                src[gid] = row
    if src.keys() != ids:
        raise ValueError("Incomplete validation coverage")
    queries = []
    cases = {}
    for block, rank, gid in rows:
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        row = src[gid]
        photo = Path(row["images"][0])
        allowed = {folder / f"{sid}_render_{view}.png" for view in ("front", "back")}
        if (
            len(row["images"]) != 1
            or photo not in allowed
            or str(photo) != row["messages"][1]["content"][0]["image"]
        ):
            raise ValueError(f"Different photograph {photo.name}")
        received = native_spec(gid, folder, 1.2)
        if a.cohort == "eight":
            received = registered_spec(
                a.root / "references" / sid / "gather" / (sid + "_specification.json"),
                received,
            )

        def emit(spec):
            return geometry_text(
                load_garmentcode(spec), stitch_lengths=True, include_placement=True
            )

        geometries = {
            "received": emit(received),
            "archived": row["geometry_text"],
            "redraft": emit(native_spec(gid, folder, None)),
        }
        roles = {}
        for view, geom in geometries.items():
            obj = json.loads(geom)
            caps = cap_edges(obj)
            edges = oriented_lengths(obj)
            if len(caps) != 4:
                raise ValueError(f"Missing cap roles {gid} {view}")
            roles[view] = dict(
                (
                    half,
                    dict(
                        sleeve=caps["right", half][0],
                        torso=caps["right", half][1],
                        torso_mm=edges[caps["right", half]][1],
                    ),
                )
                for half in ("f", "b")
            )
            record = deepcopy(row)
            key = f"{block}_{rank}_{view}"
            record.update(id=key, garment_id=key, geometry_text=geom)
            message = record["messages"][1]["content"][1]
            if message["text"].count(row["geometry_text"]) != 1:
                raise ValueError("Ambiguous geometry span in validation prompt")
            message["text"] = message["text"].replace(row["geometry_text"], geom)
            queries.append(record)
        cases[f"{block}_{rank}"] = dict(
            gid=gid,
            block=block,
            rank=rank,
            photo=digest(photo),
            camera=photo.stem.rsplit("_", 1)[1],
            roles=roles,
        )
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / "queries.jsonl"
    content = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in queries)
    if f.exists():
        if f.read_text() != content:
            raise ValueError("Query records differ from registration")
    else:
        f.write_text(content)
    record_json(
        a.out / "protocol.json",
        dict(records=digest(f), frozen=digest(a.frozen), cases=cases, n=len(queries)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "reports", "frozen", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--cohort", required=True, choices=("eight", "natural"))
    run(p.parse_args())
