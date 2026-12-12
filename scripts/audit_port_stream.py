"""Locate paired gains and losses when sewing plans change under the fixed program projection."""

import argparse
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import write

TESTS = ("oriented", "exact")
CONTROLS = ("prefix", "refilled", "dense")
REASONS = ("invalid", "unmatched", "residual", "cut", "rematch", "checker", "verified")


def reason(v):
    for label, key in zip(
        REASONS[:-1],
        ("valid", "complete", "directed", "cut_directed", "stable_cut", "verified"),
        strict=True,
    ):
        if not v[key]:
            return label
    return "verified"


def transition(a, b):
    return ("neither", "lost", "gained", "both")[2 * a + b]


def bucket(g, b):
    counts = Counter()
    for r in g:
        ports = r["ports"]["program"]
        ctrl = r[b]["program"]
        for label, x in (("ports", ports), ("control", ctrl)):
            counts[label + "_" + reason(x)] += 1
        counts[transition(ports["verified"], ctrl["verified"])] += 1
    row = {"n": len(g)}
    for label in ("ports", "control"):
        names = [label + "_" + k for k in REASONS]
        row.update({k: counts[k] for k in names})
        if sum(row[k] for k in names) != len(g):
            raise ValueError("Missing diagnosis")
    row.update({k: counts[k] for k in ("neither", "lost", "gained", "both")})
    if (
        row["gained"] + row["both"] != row["ports_verified"]
        or row["lost"] + row["both"] != row["control_verified"]
    ):
        raise ValueError("Wrong effects")
    return row


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for b in CONTROLS:
            for k in TESTS:
                for name in ("neither", "lost", "gained", "both"):
                    group = [
                        r
                        for r in g
                        if transition(r["structure"]["ports"][k], r["structure"][b][k])
                        == name
                    ]
                    table.append(
                        {
                            "support": tag,
                            "control": b,
                            "metric": k,
                            "change": name,
                            **bucket(group, b),
                        }
                    )
    return table


def run(topology, grades, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    meta = read(grades / "protocol.json")
    path = grades / part / "done.json"
    seal = read(path)
    structs = read(topology / "done.json")
    if (
        meta["code"] != digest(Path(__file__).with_name("grade_port_stream.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or meta["topology"] != digest(topology / "done.json")
        or structs["files"]["cases.json"] != digest(topology / "cases.json")
        or seal["source"] != digest(grades / "protocol.json")
    ):
        raise ValueError("Changed grades or structures")
    n = 8 if first else 500
    topology_rows = read(topology / "cases.json")
    if len(topology_rows) != 500:
        raise ValueError("Missing plans")
    rows = []
    for i, s in enumerate(topology_rows[:n], 1):
        name = f"case_{i:03d}.json"
        if seal["files"][name] != digest(grades / name):
            raise ValueError("Unsealed record")
        r = read(grades / name)
        if (
            r["source"] != seal["source"]
            or r["rank"] != i
            or s["rank"] != i
            or s["unseen"] != r["unseen"]
        ):
            raise ValueError("Wrong alignment")
        for m in ("ports", *CONTROLS):
            v = r[m]["program"]
            if v["exact_verified"] != s[m]["exact"] * v["verified"]:
                raise ValueError("Wrong topology result")
        del r["proof"]
        rows.append({**r, "structure": s})
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (part + ".csv")
    table = summarize(rows)
    write(dest, table)
    record_json(
        out / (part + ".json"),
        {
            "source": digest(path),
            "code": digest(Path(__file__)),
            "output": digest(dest),
        },
    )
    print("complete", len(rows), len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("topology", "grades", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
