"""Separate drawing and reader changes on the original direct 8B comparison."""

import argparse
import itertools
from pathlib import Path

import paired_fidelity as src
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_walk as base

STUDY = "verification_paths"
SPEC = Path("docs/verification-paths.md")
PAIRED = "27eb92c3b364dad3a83528eea475ba93425ea69516b7a8755697db0e182662a7"
METRICS = ("verified", "strict", "t2")
REASONS = ("incomplete", "reader", "raw_or_equal", "neither")


def case(r, c):
    s = r["scores"]
    arms = c["arms"]
    for name in ("geometry", "program", "continued"):
        prefix = "geometry" if name == "continued" else name
        for k in ("raw", "equal"):
            if src.validate(arms[name]["scores"][k]) != s[prefix + "_" + k]:
                raise ValueError("Changed drawing")
    if src.validate(arms["program"]["scores"]["predicted"]) != s[src.P]:
        raise ValueError("Changed emitted scores")
    a = arms["geometry"]
    b = arms["continued"]
    if a["structure"] != b["structure"] or a["trace"].get("reference_map") != b[
        "trace"
    ].get("reference_map"):
        raise ValueError("Changed correspondence")
    g = s["geometry_procedure"]
    p = s["program_procedure"]
    extra = src.validate(b["scores"]["predicted"])
    e = s[src.P]
    for left, right in ((g, extra), (p, e)):
        if any(
            left[k] != right[k]
            for k in ("complete", "matched", "n_gt", "n_pred", "generation_rejected")
        ):
            raise ValueError("Incompatible operands")
    if g["n_gt"] != p["n_gt"]:
        raise ValueError("Changed target")
    return {
        "rank": r["rank"],
        "unseen": c["unseen"],
        "path": {k: [v[k] for v in (g, extra, p, e)] for k in METRICS},
        "complete": [g["complete"], p["complete"]],
        "backup": [
            int(any(s[prefix + "_" + k]["verified"] for k in ("raw", "equal")))
            for prefix in ("geometry", "program")
        ],
        "delta": [e[k] - g[k] for k in src.POINTS],
    }


def reason(r):
    g, c, p, e = r["path"]["verified"]
    if g == e:
        raise ValueError("Expected discordant pair")
    losing = g
    other = (c, p)[losing]
    if not r["complete"][losing]:
        if other or r["backup"][losing]:
            raise ValueError("Incomplete match passed")
        return "incomplete"
    if other:
        return "reader"
    return "raw_or_equal" if r["backup"][losing] else "neither"


def summary(rows, k):
    paths = [r["path"][k] for r in rows]
    return {
        **{
            name: sum(any(x["GCPE".index(z)] for z in name) for x in paths)
            for name in ("G", "C", "P", "E", "GP", "CE", "GC", "PE", "GE", "GCPE")
        },
        "both_gain": paths.count([0, 1, 0, 1]),
        "both_loss": paths.count([1, 0, 1, 0]),
        "c_gain": sum(c > g for g, c, p, e in paths),
        "c_loss": sum(c < g for g, c, p, e in paths),
        "e_gain": sum(e > p for g, c, p, e in paths),
        "e_loss": sum(e < p for g, c, p, e in paths),
    }


def tables(rows):
    paths = []
    totals = []
    discord = []
    for subset, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        for k in METRICS:
            totals.append(
                {"subset": subset, "metric": k, "n": len(seq), **summary(seq, k)}
            )
            for code in itertools.product((0, 1), repeat=4):
                part = [r for r in seq if tuple(r["path"][k]) == code]
                paths.append(
                    {
                        "subset": subset,
                        "metric": k,
                        "path": "v" + "".join(map(str, code)),
                        "n": len(part),
                        **{
                            key: sum(r["complete"] == val for r in part)
                            for key, val in (
                                ("neither", [0, 0]),
                                ("geometry", [1, 0]),
                                ("program", [0, 1]),
                                ("both", [1, 1]),
                            )
                        },
                    }
                )
        for side in ("G", "E"):
            for category in REASONS:
                part = [
                    r
                    for r in seq
                    if r["path"]["verified"][0] != r["path"]["verified"][3]
                    and r["path"]["verified"][0] == int(side == "G")
                    and reason(r) == category
                ]
                discord.append(
                    {
                        "subset": subset,
                        "winner": side,
                        "reason": category,
                        "n": len(part),
                        "either_reader": sum(
                            r["path"]["verified"][1 if side == "G" else 2] for r in part
                        ),
                        "preserved": sum(
                            all((1 if side == "E" else -1) * v >= 0 for v in r["delta"])
                            for r in part
                        ),
                    }
                )
    return {
        "verification_paths.csv": paths,
        "verification_union.csv": totals,
        "verification_discord.csv": discord,
    }


def validate(data):
    totals = data["verification_union.csv"]
    for i, want in enumerate(
        ((76, 78, 73, 76), (81, 81, 76, 78), (109, 114, 104, 108))
    ):
        if tuple(totals[i][k] for k in "GCPE") != want:
            raise ValueError("Published scores changed")
    if (
        tuple(totals[0][k] for k in ("n", "GE", "c_gain", "c_loss", "e_gain", "e_loss"))
        != (500, 91, 5, 3, 5, 2)
        or totals[3]["n"] != 111
    ):
        raise ValueError("Changed discordance")
    for side, want in (("E", 10), ("G", 9)):
        part = [
            r
            for r in data["verification_discord.csv"]
            if r["subset"] == "all" and r["winner"] == side
        ]
        if sum(r["n"] for r in part) != 15 or sum(r["preserved"] for r in part) != want:
            raise ValueError("Changed fidelity")


def run(root, continuation, published):
    private(root)
    dest = root / STUDY
    dest.mkdir(exist_ok=True)
    parent = root / "paired_fidelity"
    seal = locked(parent / "all/done.json", PAIRED)
    meta = read(parent / "protocol.json")
    if (
        seal["source"] != digest(parent / "protocol.json")
        or tuple(meta["seals"]) != src.SEALS
        or meta["code"] != digest(Path(src.__file__))
        or digest(continuation / "all.json") != src.SEALS[2]
    ):
        raise ValueError("Changed inputs")
    _, idx = src.join(continuation)
    stamp = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "parent": PAIRED,
        "continuation": src.SEALS[2],
    }
    if not published:
        record_json(dest / "protocol.json", stamp)
    if read(dest / "protocol.json") != stamp:
        raise ValueError("Changed study")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(dest, part)
        if part == "all":
            base.check(dest, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = dest / f"case_{i:03d}.json"
            r = checked(parent, seal["files"], i)
            c = read(continuation / f.name)
            if (
                c["rank"] != i
                or c["protocol"] != digest(continuation / "protocol.json")
                or not digest(continuation / f.name) == idx[f.name] == r["input"][1]
            ):
                raise ValueError("Changed source")
            z = {
                **case(r, c),
                "source": digest(dest / "protocol.json"),
                "input": seal["files"][f.name],
            }
            if not published and (part == "first" or i > 8):
                record_json(f, z)
            if read(f) != z:
                raise ValueError("Changed path")
            rows.append(z)
            files[f.name] = digest(f)
        reports = tables(rows) if part == "all" else {}
        if reports:
            validate(reports)
        if not published:
            finish(dest, part, files, reports)
        base.check(dest, part)
        for name, t in reports.items():
            if render(t) != (dest / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Report drift")
        print(part, digest(dest / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("continuation", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
