"""Account for every discordant outcome between the two sealed 8B generators."""

import argparse
from itertools import product
from pathlib import Path

import paired_fidelity as pf
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_supervision as store

STUDY = "paired8_exclusive"
SPEC = Path("docs/paired8-exclusive.md")
ARCHIVES = {
    "paired8_direction": "0b4696febae1c7203d3e8bf0fce3e653bca8643e165e3464319df68844433150"
}
FID = "27eb92c3b364dad3a83528eea475ba93425ea69516b7a8755697db0e182662a7"
G, P, M = "geometry_procedure", "program_emitted", "program_procedure"
ENDPOINTS = ("verified", "joint")
STATES = ("neither", "geometry", "program", "both")
STAGES = (
    "rejected",
    "structure",
    "mapping",
    "declared_pass",
    "residual",
    "t2_fail",
    "cut",
    "rematch",
)
POLICIES = (
    "geometry_raw",
    "geometry_equal",
    G,
    "program_raw",
    "program_equal",
    M,
    P,
    "geometry_declared",
    "program_declared",
)


def classify(v, oriented):
    if v["generation_rejected"]:
        return "rejected"
    if not v["complete"]:
        return "mapping" if oriented else "structure"
    if v["verified"]:
        return "declared_pass"
    if v["over"]:
        return "residual"
    if not v["t2"]:
        return "t2_fail"
    if v["t1_fail"]:
        return "cut"
    return "rematch"


def state(s, k):
    return STATES[s[G][k] + 2 * s[P][k]]


def preserves(a, b):
    return int(all(a[k] >= b[k] for k in pf.POINTS))


def assess(i, checks, lookup, fid, c, primary, signatures):
    if (
        fid["input"] != signatures
        or checks["input"]["grade8"] != signatures[0]
        or c["rank"] != i
    ):
        raise ValueError("Wrong input")
    if pf.combine(primary, lookup, c) != fid["scores"]:
        raise ValueError("Replayed scores changed")
    scores = {}
    stages = {}
    for k in POLICIES:
        arm, method = k.split("_")
        entry = c["arms"][arm]
        if method == "declared":
            v = entry["scores"][method]
            z = pf.validate(v)
            stages[arm] = classify(v, entry["structure"]["oriented"])
        else:
            z = fid["scores"][k]
            a = checks["scores"][k]
            if any(z[m] != a[m] for m in ("complete", "verified", "f1_ppm")):
                raise ValueError("Direction mismatch")
            if method != "raw":
                v = lookup["results"][k]
                if (
                    v["joint"] != a["joint"]
                    or v["joint"] != v["verified"] * v["own"] * v["full_rule"]
                ):
                    raise ValueError("Joint mismatch")
                z = {**z, **{y: v[y] for y in ("joint", "full_rule", "own")}}
        h = entry["structure"]
        if z["complete"] and not h["oriented"]:
            raise ValueError("Complete without order")
        scores[k] = {**z, "oriented": h["oriented"], "exact": h["exact"]}
    return {
        "parents": signatures,
        "unseen": int(c["unseen"]),
        "scores": scores,
        "stages": stages,
    }


def tables(rows):
    if len(rows) != 500 or sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Population changed")
    summary = []
    switches = []
    paths = []
    data = [r["scores"] for r in rows]
    for m in ("complete", *ENDPOINTS, "all", "unseen"):
        for e in STATES if m not in ("all", "unseen") else ("all",):
            sub = [
                r
                for r in rows
                if (
                    m == "all" or r["unseen"]
                    if m in ("all", "unseen")
                    else state(r["scores"], m) == e
                )
            ]
            for k in POLICIES:
                z = [r["scores"][k] for r in sub]
                summary.append(
                    {
                        "metric": m,
                        "event": e,
                        "arm": k,
                        "n": len(z),
                        **{
                            f: sum(x[f] for x in z)
                            for f in (
                                "generation_rejected",
                                "oriented",
                                "exact",
                                "complete",
                                "t2",
                                "strict",
                                "verified",
                                "iou_ppm",
                                "f1_ppm",
                            )
                        },
                        **{
                            f: sum(x[f] for x in z)
                            if k in (P, G, M, "program_equal", "geometry_equal")
                            else ""
                            for f in ("joint", "full_rule", "own")
                        },
                    }
                )
            if m in ENDPOINTS and e in ("program", "geometry"):
                win, lose = (P, G) if e == "program" else (G, P)
                left = lose.split("_")[0]
                for reason in STAGES:
                    v = [r["scores"] for r in sub if r["stages"][left] == reason]
                    switches.append(
                        {
                            "metric": m,
                            "winner": e,
                            "loser_stage": reason,
                            "n": len(v),
                            "winner_declared": sum(
                                s[e + "_declared"]["verified"] for s in v
                            ),
                            "winner_joint": sum(s[win]["joint"] for s in v),
                            "loser_verified": sum(s[lose]["verified"] for s in v),
                            "loser_own": sum(s[lose]["own"] for s in v),
                            "loser_correct": sum(s[lose]["full_rule"] for s in v),
                            "preserve": sum(preserves(s[win], s[lose]) for s in v),
                            "raw_preserve": sum(
                                preserves(s[e + "_raw"], s[left + "_raw"]) for s in v
                            ),
                            "program_procedure": sum(s[M][m] for s in v),
                        }
                    )
    for m in (*ENDPOINTS, "t2"):
        for bits in product((0, 1), repeat=3):
            sub = [s for s in data if tuple(s[k][m] for k in (G, M, P)) == bits]
            paths.append(
                {
                    "metric": m,
                    **dict(zip((G, M, P), bits, strict=True)),
                    "n": len(sub),
                    "program_preserves": sum(preserves(s[P], s[G]) for s in sub),
                    "geometry_preserves": sum(preserves(s[G], s[P]) for s in sub),
                }
            )
    win = [r for r in switches if r["metric"] == "verified"]

    def count(*stages):
        return sum(r["n"] for r in win if r["loser_stage"] in stages)

    n = sum(r["n"] for r in win)
    upstream = count("rejected", "structure", "mapping")
    labels = count("declared_pass")
    if n != 30 or sum(s[G]["verified"] * s[P]["verified"] for s in data) != 61:
        raise ValueError("Discordance changed")
    gate = {
        "exclusive": n,
        "missing": upstream,
        "recovered": labels,
        "still_failed": n - upstream - labels,
        "next": "upstream"
        if upstream * 2 >= n
        else "instructions"
        if labels * 2 >= n
        else "projection",
    }
    return {
        "paired8_exclusive_" + k + ".csv": v
        for k, v in (
            ("scores", summary),
            ("cases", switches),
            ("paths", paths),
            ("decision", [gate]),
        )
    }


def run(root, val, addr, cont, full, published):
    lookup = addr / "grade/generated"
    target = root / "paired_fidelity"
    if (
        tuple(
            digest(p)
            for p in (val / "graded.json", lookup / "all/done.json", cont / "all.json")
        )
        != pf.SEALS
        or digest(target / "all/done.json") != FID
    ):
        raise ValueError("Changed sources")
    a, af = pf.inputs(lookup, "all", "grade_stitch_addresses")
    _, ff = pf.inputs(target, "all", "paired_fidelity")
    b, bf = pf.join(cont)
    if not (
        a["refs"] == read(val / "grade/protocol.json")["reference"]
        and b["scores"] == digest(val / "grade/scores.csv")
        and b["base"] == digest(val / "grade/protocol.json")
    ):
        raise ValueError("Mismatched validation references")
    orig = pf.baseline(val)
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fid": FID,
        "inputs": list(pf.SEALS),
        "helpers": signature(
            (
                "paired_fidelity",
                "exchange_generated_instructions",
                "partition_paired_t2",
                "grade_stitch_addresses",
                "draw_port_stream",
                "score_stitch_program",
            )
        ),
    }

    def process(i, items, sig):
        name = f"case_{i:03d}.json"
        c = read(cont / name)
        if digest(cont / name) != bf[name] or c["protocol"] != digest(
            cont / "protocol.json"
        ):
            raise ValueError("Wrong intervention")
        return assess(
            i,
            items[0],
            pf.checked(lookup, af, i),
            pf.checked(target, ff, i),
            c,
            orig[i - 1],
            [af[name], bf[name]],
        )

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "addr", "cont"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
