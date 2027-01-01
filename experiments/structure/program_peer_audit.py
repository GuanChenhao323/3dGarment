"""Check S488 with independent interval graph cliques and peer availability."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import networkx as nx
import numpy as np
from audit_stitch_novelty import records
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve

from experiments.structure import fit_incident_reader as source
from sewable.gen.train import target_of

STUDY = "program_peer_audit"
SPEC = Path("docs/program-peer-audit.md")
RECEIPTS = (
    "2d1adccdef0251b93c4374ac42df02d076a369829bf1e960f720328e2ca6efc7",
    "001adc7d59d17a61b1d23dea21131ccfe0b491acf2abf00bc4ca96266bf712c7",
)


def sample(obj):
    nodes = {p["name"]: (i, p) for i, p in enumerate(obj["panels"])}
    lens = tuple(len(p["edges"]) for i, p in nodes.values())
    data = {}
    for (a, b, flag), decl in zip(obj["stitches"], obj["relations"], strict=True):
        i = nodes[a[0]][0]
        j = nodes[b[0]][0]
        k = (i, a[1], j, b[1], flag)
        if k in data:
            raise ValueError("Duplicate stitch")
        if not decl:
            data[k] = (0, None)
            continue
        kind, side, r = decl
        x, e = (a, b)[1 - side]
        L = curve(nodes[x][1], e).length()
        role = {"gather": 3, "ease": 1}[kind] + side
        if kind == "gather" and r > 1.100001:
            role += 2
        data[k] = (role, (r, L, r + int(kind == "ease"), min(i, j), max(i, j)))
    order = sorted(data)
    key = lens, tuple((k, data[k][0]) for k in order)
    return (
        key,
        tuple(nodes),
        np.array([data[k][1] for k in order if data[k][0]], dtype=float).reshape(-1, 5),
    )


def verify(arr, ids, row):
    n = len(ids)
    r, L, b = arr[:, :, :3].transpose(2, 0, 1)
    pairs = arr[0, :, 3:].astype(int)
    if not (arr[:, :, 3:] == pairs).all():
        raise ValueError("Changed contact")
    compatible = np.ones((n, n), bool)
    matches = np.ones((n, n), bool)
    np.fill_diagonal(matches, False)
    scalar = np.ones(n, bool)
    by_contact = {}
    for j, k in enumerate(map(tuple, pairs)):
        gap = np.abs(r[:, None, j] - r[None, :, j])
        radius = 3 * b[:, j] / L[:, j]
        compatible &= gap <= (radius[:, None] + radius[None, :])
        hit = gap * L[:, None, j] <= 3 * b[:, None, j]
        np.fill_diagonal(hit, False)
        if k not in by_contact:
            by_contact[k] = hit.copy()
        else:
            by_contact[k] &= hit
        scalar &= hit.any(1)
        matches &= hit
    bundle = np.ones(n, bool)
    for v in by_contact.values():
        bundle &= v.any(1)
    if not compatible.all():
        np.fill_diagonal(compatible, False)
        graph = nx.from_numpy_array(compatible)
        clique = max(nx.find_cliques(graph), key=len)
    else:
        clique = list(range(n))
    accepted = (np.abs(r - np.asarray(row["point"])) * L <= 3 * b + 1e-9).all(1)
    if (
        len(clique) != len(row["members"])
        or [ids[i] for i in np.flatnonzero(accepted)] != row["members"]
        or row["conflict"] != (len(clique) < n)
        or row["ids"] != ids
        or row["n"] != n
    ):
        raise ValueError("Unverified optimum")
    out = {"clique": [ids[i] for i in clique]}
    if "neighbors" in row:
        selected = [ids.index(i) for i in row["neighbors"]]
        actual = matches[np.arange(n), selected]
        rate = matches.sum(1) / (n - 1)
        if (
            any(i == j for i, j in enumerate(selected))
            or actual.sum() != row["hits"]
            or abs(rate.sum() - row["expected"]) > 1e-9
        ):
            raise ValueError("Image exchange drift")
        out.update(
            counts=matches.sum(1).tolist(),
            hits=actual.astype(int).tolist(),
            bundle=bundle.astype(int).tolist(),
            scalar=scalar.astype(int).tolist(),
        )
    return out


def summarize(key, sub):
    counts = np.concatenate([s["counts"] for s in sub])
    hit = np.concatenate([s["hits"] for s in sub])
    rate = np.concatenate([np.array(s["counts"]) / (len(s["counts"]) - 1) for s in sub])
    choice = (rate > 0) & (rate < 1)
    return {
        "group": key,
        "groups": len(sub),
        "n": len(hit),
        "none": int((counts == 0).sum()),
        "all": int((rate == 1).sum()),
        "choice": int(choice.sum()),
        "hits": int(hit.sum()),
        "expected": round(float(rate.sum()), 6),
        "choice_hits": int(hit[choice].sum()),
        "choice_expected": round(float(rate[choice].sum()), 6),
        "whole": int((rate > 0).sum()),
        "bundle": sum(sum(s["bundle"]) for s in sub),
        "scalar": sum(sum(s["scalar"]) for s in sub),
    }


def run(root, paired, full, published):
    if digest(
        paired / "paired.json"
    ) != source.PAIRED or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Different study")
    name = "all" if full else "first"
    path = root / STUDY
    out = path / name
    parent = root / "program_conflicts" / name
    done = read(parent / "done.json")
    if (
        digest(parent / "done.json") != RECEIPTS[int(full)]
        or digest(parent / "cases.json") != done["cases"]
    ):
        raise ValueError("Wrong prior")
    if (full and not (path / "first/done.json").exists()) or (
        published and not (out / "done.json").exists()
    ):
        raise ValueError("No record")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        path / "protocol.json",
        {
            "training": config(paired),
            "code": digest(Path(__file__)),
            "spec": digest(SPEC),
            "version": nx.__version__,
        },
    )
    prior = read(parent / "cases.json")
    keys = {"rank": defaultdict(list), "named": defaultdict(list)}
    data = {}
    for i, r in enumerate(
        islice(records(paired / "program.train.jsonl"), done["n"]), 1
    ):
        if r["split"] != "train":
            raise ValueError("Wrong input")
        k, names, data[i] = sample(json.loads(target_of(r)))
        keys["rank"][k].append(i)
        keys["named"][k, names].append(i)
    rows = {}
    checks = []
    tables = []
    for key, classes in keys.items():
        reports = []
        for ids, rec in zip(classes.values(), prior[key], strict=True):
            reports.append(verify(np.stack([data[i] for i in ids]), ids, rec))
        rows[key] = reports
        checks.append(
            {
                "key": key,
                "n": len(data),
                "groups": len(reports),
                "maximum": sum(len(r["clique"]) for r in reports),
            }
        )
    for group in ("repeated", "conflict", "three"):
        sub = [
            v
            for v, r in zip(rows["named"], prior["named"], strict=True)
            if r["n"] > 1
            and (
                group == "repeated"
                or (r["conflict"] and (group != "three" or r["n"] >= 3))
            )
        ]
        if sub:
            tables.append(summarize(group, sub))
    if full and len(tables) != 3:
        raise ValueError("Empty exchange set")
    results = {"program_peer_bounds.csv": checks, "program_peer_support.csv": tables}
    source.save_tables(out, results, full and published)
    record_json(out / "cases.json", rows)
    info = {
        "parent": RECEIPTS[int(full)],
        "protocol": digest(path / "protocol.json"),
        "cases": digest(out / "cases.json"),
        "tables": {k: digest(out / k) for k in results},
    }
    record_json(out / "done.json", info)
    print(STUDY, name, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
