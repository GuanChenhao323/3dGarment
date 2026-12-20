"""Trace each list gain or loss back to an anonymous degree obstruction."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json

from experiments.structure import degree_coverage as dc

METRICS = ("degree", "graph", "sewn", "exact", "program")


def inspect(out):
    v = out["scores"]
    a = out["items"]
    cert = out["proof"]
    if (
        len(a) != v["width"]
        or not a
        or v["degree"] != int(cert["miss"] == 0)
        or len(cert["slots"]) - len(cert["available"]) != cert["miss"]
        or not v["degree"] >= v["graph"] >= v["sewn"] >= max(v["exact"], v["program"])
        or any(max(x[k] for x in a) != v[k] for k in METRICS[1:])
    ):
        raise ValueError("Inconsistent scores or matching")
    return v


def split(before, after, k):
    """Every gain goes in exactly one bin, using only the weaker list."""
    if not after[k] or before[k]:
        return None
    if not before["degree"]:
        return "missing_degree"
    if not before["graph"]:
        return "missing_graph"
    if not before["sewn"]:
        return "missing_order"
    return "missing_detail"


def transitions(rows):
    records = []
    for tag, n in dc.SUPPORT.items():
        group = [z for z in rows if tag == "all" or z[tag]]
        if len(group) != n:
            raise ValueError("Missing designs")
        for other in ("original", "presence"):
            for source, dest in ((other, "degree"), ("degree", other)):
                seq = [(r["outputs"][source], r["outputs"][dest]) for r in group]
                scores = [(inspect(a), inspect(b)) for a, b in seq]
                for k in METRICS[1:]:
                    flow = [split(a, b, k) for a, b in scores]
                    nums = {
                        s: flow.count(s)
                        for s in (
                            "missing_degree",
                            "missing_graph",
                            "missing_order",
                            "missing_detail",
                        )
                    }
                    if sum(nums.values()) != sum(b[k] > a[k] for a, b in scores):
                        raise ValueError("Unaccounted transition")
                    records.append(
                        {
                            "support": tag,
                            "source": source,
                            "destination": dest,
                            "metric": k,
                            "n": n,
                            "gains": sum(nums.values()),
                            **nums,
                            "union": sum(max(a[k], b[k]) for a, b in scores),
                        }
                    )
    return records


def run(root, refs, published):
    dc.private(root)
    study = root / "degree_coverage"
    grade = study / "grade"
    pred = study / "predict"
    for folder in (grade, pred):
        dc.base.check(folder, "all")
    code = digest(Path(dc.__file__))
    if (
        read(grade / "protocol.json")
        != {
            **read(pred / "protocol.json"),
            "pred": digest(pred / "all/done.json"),
            "baseline": dc.SEALED,
            "refs": digest(refs),
        }
        or read(pred / "protocol.json")["code"] != code
    ):
        raise ValueError("Input identity")
    files = read(grade / "all/done.json")["files"]
    original = read(pred / "all/done.json")["files"]
    rows = []
    for i in range(1, 501):
        row = checked(grade, files, i)
        p = row["outputs"]
        if (
            row["input"] != original[f"case_{i:03d}.json"]
            or row["rank"] != i
            or any(x["items"][0] != p["first"]["items"][0] for x in p.values())
        ):
            raise ValueError("Changed first choice")
        rows.append(row)
    for k, v in dc.tables(rows).items():
        if render(v) != (grade / "all" / k).read_bytes():
            raise ValueError("Summary drift")
    table = transitions(rows)
    name = "degchanges_flow.csv"
    folder = study / "changes" / "all"
    data = render(table)
    stamp = {
        "program": digest(Path(__file__)),
        "grade": digest(grade / "all/done.json"),
    }
    f = folder / name
    if not published:
        folder.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            with f.open("xb") as out:
                out.write(data)
            record_json(folder / "done.json", {**stamp, "table": digest(f)})
    if (
        read(folder / "done.json") != {**stamp, "table": digest(f)}
        or f.read_bytes() != data
        or published
        and Path("reports", name).read_bytes() != data
    ):
        raise ValueError("Changed transition table")
    print(name, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("refs", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
