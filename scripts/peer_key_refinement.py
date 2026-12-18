"""Refine graph lookup keys while keeping the original recipient set fixed."""

import argparse
import hashlib
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_peer_fields import PREVIOUS
from paired_program_peers import DEVELOPMENT, graph, locked
from peer_key_capacity import analyze
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from seam_fragments import signature

from sewable.gen.stitch_program import compact

KEYS = ("graph", "order", "curves", "layout")


def skeleton(x):
    if isinstance(x, dict):
        return {k: skeleton(t) for k, t in x.items()}
    if isinstance(x, list):
        return [skeleton(t) for t in x]
    if type(x) in (int, float):
        return None
    return x


def refinements(text):
    obj = json.loads(text)
    obj.pop("relations")
    discrete = graph(obj)
    sizes = [(p["name"], len(p["edges"])) for p in obj["panels"]]
    order = [discrete, sizes, obj["stitches"]]
    curves = [order, [[e[0] for e in p["edges"]] for p in obj["panels"]]]
    layout = [curves, obj["meta"], skeleton(obj["panels"])]
    return {
        k: hashlib.sha256((v if k == "graph" else compact(v)).encode()).hexdigest()
        for k, v in zip(KEYS, (discrete, order, curves, layout), strict=True)
    }


def results(rows):
    table = []
    certificates = {}
    for subset in ("repeat", "verified"):
        last = {}
        for k in KEYS:
            eligible = [
                {**r, "key": r["keys"][k]}
                for r in rows
                if subset == "repeat" or r["scores"]["emitted"]["verified"]
            ]
            proof, t = analyze(eligible)
            certificates[subset + "_" + k] = proof
            for row in t:
                if row["support"] != "all":
                    continue
                level = row["level"]
                if level in last:
                    old = last[level]
                    if not (
                        row["ceiling"] >= old["ceiling"]
                        and row["unavoidable_loss"] <= old["unavoidable_loss"]
                        and row["conflicting_hits"] <= old["conflicting_hits"]
                        and row["emitted"] == old["emitted"]
                        and row["n"] == old["n"]
                    ):
                        raise ValueError("Groups do not refine")
                last[level] = row
                table.append({**row, "support": subset, "key": k})
    return certificates, table


def run(val, peers, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    base = peers / "grade"
    if digest(base / "all/done.json") != PREVIOUS or not peers.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Wrong grade")
    meta, f = inputs(base, "all", "grade_program_peers")
    _, texts, _ = answers(val.parent / "paired", val, False)
    rows = []
    for i in range(1, 501):
        r = checked(base, f, i)
        if r["requests"] and r["owners"]:
            keys = refinements(texts["program"][i - 1])
            if keys["graph"] != r["key"]:
                raise ValueError("Different input")
            rows.append({**r, "keys": keys})
    if len(rows) != 110:
        raise ValueError("Different subset")
    if first:
        initial = {r["key"] for r in rows[:8]}
        rows = [r for r in rows if r["key"] in initial]
    proof, table = results(rows)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "grade": PREVIOUS,
        "validation": DEVELOPMENT,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "peer_key_capacity",
                    "certify_instruction_capacity",
                    "grade_program_peers",
                    "grade_peer_fields",
                )
            ),
        },
    }
    out = peers / "refinement"
    part = "first" if first else "all"
    folder = out / part
    name = "peer_key_refinement.csv"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if (
            old != stamp
            or digest(folder / "certificates.json") != idx["all/certificates.json"]
            or read(folder / "certificates.json") != proof
            or any(
                render(table) != p.read_bytes()
                for p in (folder / name, Path("reports") / name)
            )
        ):
            raise ValueError("Changed results")
        print("Verified refinement")
        return
    folder.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", stamp)
    if not first:
        _, idx = inputs(out, "first", Path(__file__).stem)
        src = out / "first/certificates.json"
        if digest(src) != idx["first/certificates.json"] or any(
            proof[u][k] != v for u, m in read(src).items() for k, v in m.items()
        ):
            raise ValueError("Pilot changed")
    record_json(folder / "certificates.json", proof)
    finish(
        out,
        part,
        {part + "/certificates.json": digest(folder / "certificates.json")},
        {} if first else {name: table},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("peers", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
