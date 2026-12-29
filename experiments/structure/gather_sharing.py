"""Compare common ratio constraints across stable native response groups."""

import argparse
import math
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import gather_response as prev
from experiments.structure import shared_gather_intervals as calc

STUDY = "gather_sharing"
SPEC = Path("docs/gather-sharing.md")


def evaluate(i, row, ref, folders):
    if not row["tested"]:
        return {"tested": 0}
    if row["status"] != "ok":
        raise ValueError("No verified native baseline")
    p, g, hashes = prev.trace.locate(ref, folders)
    if hashes != row["hashes"]:
        raise ValueError("Reference drift")
    seams = row["seams"]
    truth = prev.native.gathers(g)
    raw = [truth[tuple(s["donor"]), tuple(s["receiver"])] for s in seams]
    tracked = {path for s in seams for path in s["params"]}
    hs = {
        ".".join(path): h for path, h in prev.native.controls(p.meta["design"], tracked)
    }
    if (
        hs.keys() != row["edits"].keys()
        or prev.native.stats(seams, row["edits"])[0] != row["stats"]
    ):
        raise ValueError("Changed native probes")
    columns = {
        k: ([math.copysign(s, hs[k]) for s in prev.native.STEPS], v["columns"])
        for k, v in sorted(row["edits"].items())
        if v["status"] == "ok"
    }
    result = calc.score(i, seams, raw, columns)
    if result["metrics"]["bundle"]["groups"] != row["stats"]["bundles"]:
        raise ValueError("Bundle discrepancy")
    return {"tested": 1, "controls": list(columns), **result}


def tables(rows):
    seq = [r for r in rows if r["tested"]]
    if len(seq) != 26:
        raise ValueError("Different witness count")
    counts = []
    by = []
    for label, rr in (
        ("all", seq),
        ("multiple", [r for r in seq if r["metrics"]["bundle"]["groups"] >= 3]),
        ("linked", [r for r in seq if r["stats"]["multiple"]]),
    ):
        header = {"group": label, "n": len(rr)}
        counts.append(
            {
                **header,
                **{k: sum(r["stats"][k] for r in rr) for k in seq[0]["stats"]},
                "random_trials": calc.PERM * len(rr),
            }
        )
        for method in seq[0]["metrics"]:
            by.append(
                {
                    **header,
                    "method": method,
                    **{
                        k: sum(r["metrics"][method][k] for r in rr)
                        for k in seq[0]["metrics"][method]
                    },
                }
            )
    g = counts[1]
    return {
        "gather_sharing_counts.csv": counts,
        "gather_sharing_groups.csv": by,
        "gather_sharing_gate.csv": [
            {
                "n": g["n"],
                "eligible": g["advance"],
                "advance": int(g["n"] > 0 and g["advance"] * 2 >= g["n"]),
            }
        ],
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    stats = refs.parent / "sft.stats.json"
    for k, p in {
        "refs": refs,
        "paired": paired / "paired.json",
        "stats": stats,
        "native": Path(prev.native.__file__),
        "code": Path(prev.__file__),
    }.items():
        if digest(p) != cfg[k]:
            raise ValueError("Changed source " + k)
    folders = [Path(v).resolve().parent for v in read(stats)["cfg"]["gcd_index"]]
    if any(
        not d.is_relative_to(Path.home().resolve() / "sim_outputs") for d in folders
    ):
        raise ValueError("Private archives only")
    if full:
        prev.pred.old.base.check(root / STUDY, "first")
    tag = {
        "archives": {prev.STUDY: receipt},
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "calc": digest(Path(calc.__file__)),
        "source": digest(root / prev.STUDY / "protocol.json"),
    }
    pop = prev.pred.old.cohort(paired, refs)
    prev.pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(i, items[0], pop[i - 1], folders),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
