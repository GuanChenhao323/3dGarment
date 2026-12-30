"""Join archived sewing trajectories with their original placements and audit the published transfer."""

import argparse
from pathlib import Path

from experiments.assembly import generated_zones as g


def audit(root, published):
    folder = root / "generated_zones"
    stamp = g.read(folder / "protocol.json")
    if (
        stamp["code"] != g.digest(Path(g.__file__))
        or stamp["spec"] != g.digest(g.SPEC)
        or stamp["intervention"] != g.digest(Path(g.z.__file__))
    ):
        raise ValueError("Code drift")
    for name in ("first", "all"):
        receipt = g.read(folder / name / "done.json")
        if receipt["source"] != g.digest(folder / "protocol.json") or any(
            g.digest(folder / k) != v for k, v in receipt["files"].items()
        ):
            raise ValueError("Archive drift")
    cross = root / "assembly_crossings"
    if (
        g.digest(cross / "all/done.json") != g.ARCH
        or g.digest(cross / "results.json")
        != g.read(cross / "all/done.json")["files"]["results.json"]
    ):
        raise ValueError("Original crossings changed")
    source = {r["rank"]: r for r in g.read(cross / "results.json")}
    result = g.read(folder / "results.json")
    pilot = g.read(folder / "pilot.json")
    if (
        len(result) != 7
        or set(source) != {r["rank"] for r in result}
        or result[:1] != pilot
    ):
        raise ValueError("Cohort changed")
    expected = next(
        i
        for i, r in source.items()
        if all(not r[a]["states"][0]["remote"] for a in g.ARMS)
    )
    if pilot[0]["rank"] != expected:
        raise ValueError("Pilot selection changed")
    for r in result:
        i = r["rank"]
        if dict(stamp["study"]["selected"])[i] != r["winner"]:
            raise ValueError("Verification changed")
        for a in g.ARMS:
            state = r[a]
            if state["initial"] != source[i][a]["states"][0]["remote"]:
                raise ValueError("Initial count changed")
            if state["initial"]:
                if set(state) != {"initial"} or any(
                    g.qualifies(state, m) for m in g.MODES
                ):
                    raise ValueError("Initially intersecting trial counted")
                continue
            equal = True
            for m in g.MODES:
                v = state[m]
                if len(v["steps"]) != 400 or len(v["frames"]) != 40:
                    raise ValueError("Incomplete run")
                for j, s in enumerate(v["steps"]):
                    if j % 10 == 9 and s["after"] != v["frames"][j // 10]["n"]:
                        raise ValueError("Frame count changed")
                    if m == "original":
                        if s["after"] != s["before"] or s["moved"] or s["whole"]:
                            raise ValueError("Baseline modified")
                    else:
                        if s["after"] or bool(s["before"]) != bool(s["moved"]):
                            raise ValueError("Incorrect rollback")
                        other = state["original"]["steps"][j]
                        if equal and any(
                            s[k] != other[k] for k in ("start", "proposal", "before")
                        ):
                            raise ValueError("Early change")
                        equal = equal and not s["before"]
                end = v["frames"][-1]
                base = state["original"]["frames"][-1]
                good = not any(s["after"] or s["whole"] for s in v["steps"]) and all(
                    end[k] <= base[k] + t
                    for k, t in (("gap", 0.1), ("depth", 1.0), ("strain", 0.01))
                )
                if good != g.qualifies(state, m):
                    raise ValueError("Inconsistent limits")
    tables = g.tables(result)
    for k, rows in tables.items():
        if g.render(rows) != (folder / "all" / k).read_bytes() or (
            published and g.render(rows) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Report mismatch")
    print("verified", len(result), "pairs", tables["generated_zone_gate.csv"][0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    audit(**vars(p.parse_args()))
