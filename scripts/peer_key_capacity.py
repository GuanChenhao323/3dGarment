"""Certify how many successes one fixed instruction vector per generated graph can cover."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from certify_instruction_capacity import select, verify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_peer_fields import PREVIOUS
from predict_stitch_program import digest, read, record_json
from program_peer_tables import conflict
from seam_fragments import signature

LEVELS = {
    "kind": {"kind"},
    "side": {"kind", "donor"},
    "correct": {"kind", "donor", "value"},
}


def certificate(vectors, level):
    adj = [set() for _ in vectors]
    for i, j in combinations(range(len(adj)), 2):
        a, b = vectors[i], vectors[j]
        if not a or a.keys() != b.keys():
            raise ValueError("Different address sets")
        if any(conflict(x, b[k]) in LEVELS[level] for k, x in a.items()):
            adj[i].add(j)
            adj[j].add(i)
    chosen, proof = select(adj)
    verify(adj, chosen, proof)
    return {"pairs": sum(map(len, adj)) // 2, "selected": chosen, "proof": proof}


def hit(s, k, n):
    return int(s[k] == n)


def analyze(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["requests"]:
            groups[r["key"]].append(r)
    proof = {}
    out = []
    for tag in ("all", "repeat", "variable"):
        for level in LEVELS:
            t = Counter()
            for key, group in groups.items():
                if tag != "all" and not group[0]["owners"]:
                    continue
                if tag == "variable" and all(
                    x == "emitted" for x in group[0]["owners"].values()
                ):
                    continue
                vectors = [r["requests"] for r in group]
                n = len(vectors[0])
                seen = {}
                results = {}
                for m in ("emitted", "procedure"):
                    hits = [
                        j for j, r in enumerate(group) if hit(r["scores"][m], level, n)
                    ]
                    seen[m] = hits
                    results[m] = certificate([vectors[j] for j in hits], level)
                full = certificate(vectors, level)
                proof.setdefault(key, {})[level] = {
                    "ranks": [r["rank"] for r in group],
                    "hits": seen,
                    "bounds": results,
                    "all": full,
                }
                e = results["emitted"]
                if results["procedure"]["pairs"]:
                    raise ValueError("Observed conflicting lookup successes")
                size = len(seen["emitted"])
                cap = len(full["selected"])
                t.update(
                    groups=1,
                    n=len(group),
                    emitted=size,
                    procedure=len(seen["procedure"]),
                    ceiling=cap,
                    pairs=full["pairs"],
                    conflicting_hits=e["pairs"],
                    incompatible_groups=int(bool(e["pairs"])),
                    unavoidable_loss=size - len(e["selected"]),
                    exceeding_keys=int(size > cap),
                    excess=max(0, size - cap),
                )
            out.append({"support": tag, "level": level, **t})
    return proof, out


def run(root, first, published):
    base = root / "grade"
    if digest(base / "all/done.json") != PREVIOUS or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Different inputs")
    meta, f = inputs(base, "all", "grade_program_peers")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "grade": PREVIOUS,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "grade_program_peers",
                    "grade_peer_fields",
                    "certify_instruction_capacity",
                    "program_peer_tables",
                )
            ),
        },
    }
    out = root / "key_capacity"
    out.mkdir(exist_ok=True)
    part = "first" if first else "all"
    folder = out / part
    name = "peer_key_capacity.csv"
    rows = [checked(base, f, i) for i in range(1, 501)]
    if first:
        rows = [r for r in rows if r["key"] in {q["key"] for q in rows[:8]}]
    proof, table = analyze(rows)
    if published:
        prev, _ = inputs(out, "all", Path(__file__).stem)
        if (
            prev != stamp
            or read(folder / "certificates.json") != proof
            or any(
                render(table) != p.read_bytes()
                for p in (folder / name, Path("reports") / name)
            )
        ):
            raise ValueError("Changed certificate")
        print("Verified fixed graph bounds")
        return
    record_json(out / "protocol.json", stamp)
    if not first:
        _, idx = inputs(out, "first", Path(__file__).stem)
        p = out / "first/certificates.json"
        if digest(p) != idx["first/certificates.json"] or any(
            proof[k] != v for k, v in read(p).items()
        ):
            raise ValueError("Changed pilot")
    folder.mkdir(exist_ok=True)
    record_json(folder / "certificates.json", proof)
    finish(
        out,
        part,
        {part + "/certificates.json": digest(folder / "certificates.json")},
        {} if first else {name: table},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
