"""Check the sealed per-step trajectory records and independently apply the advancement rule."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.assembly import terminal_zones as study


def verify(root, first, published):
    folder = root / "terminal_zones"
    stamp = read(folder / "protocol.json")
    if stamp["code"] != digest(Path(study.__file__)) or stamp["spec"] != digest(
        study.SPEC
    ):
        raise ValueError("Changed simulator intervention")
    if (
        digest(root / "edge_prefix/all/done.json") != stamp["prefix"]
        or digest(root / "assembly_forces/all/done.json") != stamp["input"]
    ):
        raise ValueError("Original study changed")
    for key in ("edge_prefix", "assembly_forces"):
        src = root / key
        if (
            digest(src / "results.json")
            != read(src / "all/done.json")["files"]["results.json"]
        ):
            raise ValueError("Original results differ")
    for part in ["first"] if first else ["first", "all"]:
        receipt = read(folder / part / "done.json")
        if receipt["source"] != digest(folder / "protocol.json") or any(
            digest(folder / k) != v for k, v in receipt["files"].items()
        ):
            raise ValueError("Record changed")
    rows = read(folder / ("pilot.json" if first else "results.json"))
    prior = read(root / "edge_prefix/results.json")
    sources = [r for r in read(root / "assembly_forces/results.json") if r["clear"]]
    if len(rows) != (1 if first else 6) or rows[:1] != read(folder / "pilot.json"):
        raise ValueError("Pilot mismatch")
    for row, ref, source in zip(
        rows, prior[: len(rows)], sources[: len(rows)], strict=True
    ):
        if row["rank"] != ref["rank"] or row["rank"] != source["rank"]:
            raise ValueError("Source order changed")
        if row["original"]["frames"] != [
            {**r, **{k: t[k] for k in ("peak", "strain", "depth")}}
            for r, t in zip(
                ref["base"]["frames"], row["original"]["frames"], strict=True
            )
        ]:
            raise ValueError("Baseline frames changed")
        for m in study.MODES:
            data = row[m]
            if len(data["frames"]) != 40 or len(data["steps"]) != 400:
                raise ValueError("Incomplete trajectory")
            start = ref["base"]["first"]
            if data["steps"][:start] != row["original"]["steps"][:start]:
                raise ValueError("Premature intervention")
            for j, step in enumerate(data["steps"]):
                if (
                    j == start
                    and step["proposal"] != row["original"]["steps"][j]["proposal"]
                ):
                    raise ValueError("New first proposal")
                if j % 10 == 9 and step["after"] != data["frames"][j // 10]["n"]:
                    raise ValueError("Endpoint mismatch")
                if m == "original":
                    if (
                        step["before"] != step["after"]
                        or step["rounds"]
                        or step["moved"]
                        or step["whole"]
                    ):
                        raise ValueError("Baseline modified")
                else:
                    if (
                        step["after"]
                        or bool(step["before"]) != bool(step["moved"])
                        or bool(step["before"]) != bool(step["rounds"])
                        or not 0 <= step["rounds"] <= 8
                    ):
                        raise ValueError("Invalid intervention record")
    if first:
        print("verified pilot")
        return
    tables = study.tables(rows)
    for k, values in tables.items():
        if render(values) != (folder / "all" / k).read_bytes() or (
            published and Path("reports", k).read_bytes() != render(values)
        ):
            raise ValueError("Aggregate mismatch")
    eligible = []
    for d in tables["terminal_zones.csv"]:
        m = d["method"]
        if m == "original":
            continue
        hits = 0
        gap = 0.0
        whole = 0
        for r in rows:
            a, b = r[m]["frames"][-1], r["original"]["frames"][-1]
            gap += a["gap"]
            local = sum(s["whole"] for s in r[m]["steps"])
            whole += local
            hits += int(
                not local
                and all(
                    a[k] <= b[k] + t
                    for k, t in (("gap", 0.1), ("depth", 1.0), ("strain", 0.01))
                )
            )
        if d["qualified"] != hits or d["eligible"] != int(hits >= 4 and not whole):
            raise ValueError("Decision mismatch")
        if d["eligible"]:
            eligible.append((-hits, gap, m != "restore", m))
    print("advance", min(eligible)[-1] if eligible else "neither")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    flags = parser.add_mutually_exclusive_group()
    for option in ("first", "published"):
        flags.add_argument("--" + option, action="store_true")
    verify(**vars(parser.parse_args()))
