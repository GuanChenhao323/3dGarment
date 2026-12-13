"""Independent comparison of sealed starts under the same branch budget."""

import argparse
from pathlib import Path

from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE, N
from predict_panel_boundaries import HORIZON, NEXT, POLICIES, SOURCES, encode, second
from predict_stitch_program import digest, read, record_json
from restart_first_panel import collapse
from score_anonymous_beam import shape
from seam_fragments import signature
from trace_panel_search import survival
from train_contact_order import ARMS


def evaluate(g, d):
    starters = [tuple(p) for p, _ in d["starts"]]
    q = [tuple(p) for p, _ in d["pairs"]]
    values = [v for p, v in d["pairs"]]
    if (
        len(starters) > 8
        or len(set(starters)) != len(starters)
        or len(q) != len(set(q))
        or values != sorted(values, reverse=True)
    ):
        raise ValueError("Unexpected proposal budget")
    for p in starters:
        if not 4 <= len(p) <= 11 or p[-1] != NEXT or p.count(NEXT) != 1:
            raise ValueError("Invalid start")
        encode(p)
    for p in q:
        if not second(p) or p[: p.index(NEXT) + 1] not in starters or len(p) > HORIZON:
            raise ValueError("Invalid pair")
        encode(p)
    a = survival(g, collapse(starters))
    x, y, z = (survival(g, collapse(p))["panel2"] for p in (q, q[:8], q[:1]))
    if not z <= y <= x <= a["panel1"]:
        raise ValueError("Impossible prefix")
    return {
        "slots": len(starters),
        "lengths": len(set(map(len, starters))),
        "pairs": len(q),
        "available": int(bool(q)),
        "first": a["panel1"],
        "pool": x,
        "eight": y,
        "best": z,
    }


def tables(items):
    results = []
    pairs = []
    for arm in SOURCES:
        for s in ("all",) if arm == "internal" else ("all", *FAMILIES):
            for m in ARMS:
                part = [
                    r[m]
                    for r in items
                    if r["input"] == arm and (s == "all" or r["family"] == s)
                ]
                pre = {"support": s, "input": arm, "method": m, "n": len(part)}
                for k in POLICIES:
                    results.append(
                        {
                            **pre,
                            "policy": k,
                            **{
                                metric: sum(x[k][metric] for x in part)
                                for metric in part[0][k]
                            },
                        }
                    )
                for metric in ("first", "pool", "eight", "best"):
                    diff = [x["stratified"][metric] - x["ranked"][metric] for x in part]
                    pairs.append(
                        {
                            **pre,
                            "metric": metric,
                            "gain": diff.count(1),
                            "loss": diff.count(-1),
                            "tie": diff.count(0),
                        }
                    )
    return {"scores.csv": results, "moves.csv": pairs}


def run(audit, pred, out, first):
    part = "first" if first else "all"
    a, b = [read(d / "protocol.json") for d in (audit, pred)]
    pa = read(audit / "all/done.json")
    pb = read(pred / part / "done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or a["source"][1:3] != b["external"]
        or a["paired"] != b["paired"]
        or pa["source"] != digest(audit / "protocol.json")
        or pb["source"] != digest(pred / "protocol.json")
        or b["code"] != digest(Path(__file__).with_name("predict_panel_boundaries.py"))
        or a["helpers"] != signature(a["helpers"])
        or b["helpers"] != signature(b["helpers"])
    ):
        raise ValueError("Study changed")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "audit": digest(audit / "all/done.json"),
            "pred": pb["source"],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Check pilot")
    items = []
    saved = {}
    for arm in SOURCES:
        width = 8 if arm == "internal" else N
        for j in range(width if first else N * SAMPLE):
            name = f"{arm}_{j + 1:03d}.json"
            if (
                digest(audit / name) != pa["files"][name]
                or digest(pred / name) != pb["files"][name]
            ):
                raise ValueError("Changed prediction")
            u, v = [read(d / name) for d in (audit, pred)]
            if (
                u["arm"] != arm
                or v["input"] != arm
                or not u["rank"] == v["rank"] == j + 1
                or u["source"] != pa["source"]
                or v["source"] != pb["source"]
            ):
                raise ValueError("Unpaired")
            g = shape([z[0] for z in u["steps"]])
            entry = {
                "source": stamp,
                "input": arm,
                "family": u["family"],
                "target": pa["files"][name],
                "blind": pb["files"][name],
            }
            for m in ARMS:
                entry[m] = {k: evaluate(g, v[m][k]) for k in POLICIES}
                x, y = entry[m].values()
                if x["slots"] != y["slots"] or x["lengths"] > y["lengths"]:
                    raise ValueError("Unmatched budget")
            dest = out / name
            if not first and j < width:
                if digest(dest) != pilot["files"][name] or read(dest) != entry:
                    raise ValueError("Pilot changed")
            else:
                record_json(dest, entry)
            items.append(entry)
            saved[name] = digest(dest)
        print(arm, len(items), flush=True)
    if len(pb["files"]) != len(saved):
        raise ValueError("Dropped records")
    finish(out, part, saved, tables(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
