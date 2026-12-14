"""Score sealed visual picks against the independent contour-level diagnostic."""

import argparse
from pathlib import Path

import numpy as np
from contrast_contact_beam import MODES, choose
from diagnose_contact_beam import LEVELS, groups
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_joint_runs import effect
from seam_fragments import signature
from summarize_visual_mates import interval


def compare(d, g, r):
    if len(d["beam"]) != len(g["levels"]) or r["picks"]["mean"] != d["pick"]:
        raise ValueError("Different beam")
    scores = {}
    for m in MODES:
        j = r["picks"][m]
        if m != "mean" and j != choose(d["beam"], r["scores"][m]):
            raise ValueError("Changed selection")
        level = 0 if j is None else g["levels"][j]
        scores[m] = {k: int(level >= v) for v, k in enumerate(LEVELS, 1)}
        scores[m]["switched"] = int(j != d["pick"])
    if sum(scores["mean"].values()) != g["selected"]:
        raise ValueError("Different anchor")
    return {**g, "scores": scores}


def tables(rows):
    stats = []
    pairs = []
    for tag, seq in [
        *groups(rows),
        (
            "recoverable",
            [
                r
                for r in rows
                if r["group"] not in ("empty", "complete")
                and r["selected"] < 4 == r["best"]
            ],
        ),
    ]:
        if not seq:
            continue
        values = {}
        for m in MODES:
            values[m] = np.array([[r["scores"][m][k] for k in LEVELS] for r in seq])
            stats.append(
                dict(
                    support=tag,
                    n=len(seq),
                    method=m,
                    switched=sum(r["scores"][m]["switched"] for r in seq),
                    **dict(zip(LEVELS, values[m].sum(0).tolist(), strict=True)),
                )
            )
        for b in ("mean", "shuffled", "shift"):
            z = values["image"] - values[b]
            for k, d, v in zip(LEVELS, z.T, interval(z), strict=True):
                pairs.append(effect(tag, "image", b, k, d, v))
    return {"choices.csv": stats, "changes.csv": pairs}


def run(draw, diag, pred, out, first):
    part = "first" if first else "all"
    roots = (draw, diag, pred)
    meta = [read(v / "protocol.json") for v in roots]
    src = [
        read(v / k / "done.json")
        for v, k in zip(roots, ("all", "all", part), strict=True)
    ]
    for root, m, s, code in zip(
        roots,
        meta,
        src,
        ("draw_role_amount", "diagnose_contact_beam", "contrast_contact_beam"),
        strict=True,
    ):
        if (
            m["helpers"] != signature(m["helpers"])
            or s["source"] != digest(root / "protocol.json")
            or m["code"] != digest(Path(__file__).with_name(code + ".py"))
        ):
            raise ValueError("Stale archive")
    if not out.resolve().is_relative_to(Path.home().resolve()) or not meta[1][
        "sources"
    ][0] == meta[2]["source"] == digest(draw / "all/done.json"):
        raise ValueError("Different draws")
    fit = pred / part / "fit.json"
    state = read(fit)
    if src[2]["files"][part + "/fit.json"] != digest(fit) or state["n"] != (
        128 if first else 10000
    ):
        raise ValueError("Training drift")
    for m in ("image", "shuffled"):
        info = state["models"][m]
        if info["weights"] != digest(pred / part / (m + ".pt")) or len(
            info["loss"]
        ) != (2 if first else 18):
            raise ValueError("Model changed")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": [digest(v / "protocol.json") for v in roots],
            "helpers": signature(
                ("score_joint_runs", "summarize_visual_mates", "draw_port_stream")
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != stamp:
        raise ValueError("Pilot drift")
    rows = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        d, g = [
            checked(v, s["files"], i) for v, s in zip(roots[:2], src[:2], strict=True)
        ]
        row = read(pred / part / name)
        if (
            row["rank"] != i
            or row["source"] != src[2]["source"]
            or digest(pred / part / name) != src[2]["files"][name]
            or not g["inputs"][0] == row["input"] == src[0]["files"][name]
        ):
            raise ValueError("Stale row")
        rows.append(compare(d, g, row))
    evidence = out / part / "inputs.json"
    evidence.parent.mkdir(exist_ok=True)
    record_json(
        evidence,
        [
            digest(v / k / "done.json")
            for v, k in zip(roots, ("all", "all", part), strict=True)
        ],
    )
    finish(out, part, {part + "/inputs.json": digest(evidence)}, tables(rows))
    print("evaluated", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "diag", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
