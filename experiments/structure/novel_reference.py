"""Check source lengths, decoded geometry and anonymously serialized references."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import novel_realization as source
from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand

STUDY = "novel_reference"
SPEC = Path("docs/novel-reference.md")
RECEIPT = "bee909ba7101b958e50aac5410d4534a0978009c45591a7e4c2a61e9ed3a5ce6"
ARM = "coupled_declared"


def evaluate(row, ref):
    if not row["novel"]:
        return {"novel": 0}
    obj = json.loads(ref["geometry_text"])
    g, t, codes = source.supplied(ref)
    decoded = source.audit.reference(ref)[0]
    p = source.parse_output(compact(g), "geometry")[0]
    if t != row["actions"] or codes != row["generated"]["rules"]["declared"]:
        raise ValueError("Different program")
    names = {
        a["name"]: b["name"] for a, b in zip(g["panels"], obj["panels"], strict=True)
    }
    lengths = {}
    for a, b, _, u, v in obj["stitches"]:
        lengths[tuple(a)] = u
        lengths[tuple(b)] = v
    who = row["generated"]["owners"][ARM]
    failed = set(row["proof"][who][ARM + "_final_missed"])
    final = row["scores"][ARM]["final"]
    if not final["valid"] or len(failed) != final["bad_address"]:
        raise ValueError("Missing solution")
    events = []
    for j, op in enumerate(expand(g, codes)):
        a, b = ((names[k], pos) for k, pos in op[1:3])
        stored = seam_line_residual(
            op[0], lengths[a], lengths[b], op[3] if len(op) > 3 else None
        )
        initial = source.audit.residual(decoded, [op[0], a, b, *op[3:]])
        anon = source.audit.residual(p, op)
        if (anon > 3) != (j in row["target_bad"]):
            raise ValueError("Target changed")
        events.append(
            {
                "kind": op[0],
                "stored": stored,
                "decoded": initial,
                "anonymous": anon,
                "generated_bad": int(j in failed),
            }
        )
    return {
        "novel": 1,
        "events": events,
        "target_cut_fail": int(bool(source.audit.failures(p))),
        **{
            k: final[k]
            for k in ("address", "address_cut", "joint", "complete", "t1_fail")
        },
    }


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(seq) != 42:
        raise ValueError("Wrong support")
    out = []
    for kind in ("all", "seam_equal", "ease", "gather"):
        events = [
            e for r in seq for e in r["events"] if kind == "all" or e["kind"] == kind
        ]
        counts = Counter()
        for e in events:
            a, b, c = (int(e[k] > 3) for k in ("stored", "decoded", "anonymous"))
            counts.update(
                stored=a,
                decoded=b,
                anon=c,
                introduced=b * (1 - a),
                cleared=a * (1 - b),
                renamed=int(c != b),
                generated=e["generated_bad"],
                shared=e["generated_bad"] * c,
                over10=int(e["anonymous"] > 10),
            )
        out.append(
            {
                "kind": kind,
                "n": len(events),
                **{
                    k: counts[k]
                    for k in (
                        "stored",
                        "decoded",
                        "anon",
                        "introduced",
                        "cleared",
                        "renamed",
                        "generated",
                        "shared",
                        "over10",
                    )
                },
            }
        )
    groups = []
    for basis in ("stored", "anonymous"):
        for clean in (1, 0):
            sub = [
                r for r in seq if int(all(e[basis] <= 3 for e in r["events"])) == clean
            ]
            groups.append(
                {
                    "basis": basis,
                    "clean": clean,
                    "n": len(sub),
                    **{
                        k: sum(r[k] for r in sub)
                        for k in (
                            "target_cut_fail",
                            "address",
                            "address_cut",
                            "joint",
                            "complete",
                            "t1_fail",
                        )
                    },
                }
            )
    return {"novel_reference.csv": out, "novel_reference_groups.csv": groups}


def run(root, paired, refs, full, published):
    cfg = read(root / source.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(source.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Source drift")
    tag = {
        "archives": {source.STUDY: RECEIPT},
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "src": cfg["code"],
    }
    if full:
        source.store.old.base.check(root / STUDY, "first")
    pop = source.store.old.cohort(paired, refs)
    source.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items[0], pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)

    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
