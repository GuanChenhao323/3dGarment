"""Compare sealed contact-order searches against the previously verified target graphs."""

import argparse
from pathlib import Path

from audit_external_search import TOTAL, linear
from beam_prefix import choices
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, N
from measure_external_fronts import key
from predict_contact_order import SOURCES, unpack_tree
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from trace_panel_search import survival
from train_contact_order import ARMS


def metrics(g, record):
    h = survival(g, unpack_tree(record["tree"]))
    b = record["beam"]
    pick = choices(b)["mean"]
    if pick != record["pick"]:
        raise ValueError("Changed selection")
    counts = []
    exact = []
    kept = []
    for row in b:
        s = shape(row["actions"])
        counts.append(int(len(s[0]) == len(g[0])))
        exact.append(int(key(g) == key(s)))
        kept.append(survival(g, linear(row["actions"]))["panel2"])
    h.update(
        completed=int(bool(b)),
        complete2=max(kept, default=0),
        beam_count=max(counts, default=0),
        beam_exact=max(exact, default=0),
        count=counts[pick] if b else 0,
        exact=exact[pick] if b else 0,
    )
    if not (
        h["exact"] <= h["beam_exact"] <= h["complete2"] <= h["panel2"]
        and h["exact"] <= h["count"] <= h["beam_count"] <= h["completed"]
    ):
        raise ValueError("Inconsistent search results")
    return h


def tables(items):
    scores = []
    changes = []
    for arm in SOURCES:
        for group in ("all",) if arm == "internal" else ("all", *FAMILIES):
            arr = [
                z
                for z in items
                if z["input"] == arm and (group == "all" or z["family"] == group)
            ]
            prefix = {"support": group, "input": arm, "n": len(arr)}
            for mode in ARMS:
                scores.append(
                    {
                        **prefix,
                        "method": mode,
                        **{k: sum(y[mode][k] for y in arr) for k in arr[0][mode]},
                    }
                )
            for k in arr[0]["native"]:
                d = [v["contact"][k] - v["native"][k] for v in arr]
                changes.append(
                    {
                        **prefix,
                        "metric": k,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        "tie": d.count(0),
                    }
                )
    return {"scores.csv": scores, "moves.csv": changes}


def run(audit, pred, out, first):
    part = "first" if first else "all"
    a = read(audit / "protocol.json")
    b = read(pred / "protocol.json")
    ga = read(audit / "all/done.json")
    gb = read(pred / part / "done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or a["paired"] != b["paired"]
        or a["source"][1:3] != b["external"]
        or ga["source"] != digest(audit / "protocol.json")
        or gb["source"] != digest(pred / "protocol.json")
        or b["code"] != digest(Path(__file__).with_name("predict_contact_order.py"))
        or b["helpers"] != signature(b["helpers"])
        or a["code"] != digest(Path(__file__).with_name("audit_external_search.py"))
        or a["helpers"] != signature(a["helpers"])
        or (b["small"] and not first)
    ):
        raise ValueError("Different protocols")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "audit": digest(audit / "all/done.json"),
            "pred": gb["source"],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot missing")
    files = {}
    items = []
    for arm in SOURCES:
        width = 8 if arm == "internal" else N
        for i in range(1, 1 + (width if first else TOTAL)):
            name = f"{arm}_{i:03d}.json"
            parsed = []
            for root, proof in ((audit, ga), (pred, gb)):
                f = root / name
                if digest(f) != proof["files"][name]:
                    raise ValueError("Stale predictions")
                r = read(f)
                if r["source"] != proof["source"] or r["rank"] != i:
                    raise ValueError("Wrong item")
                parsed.append(r)
            u, v = parsed
            if u["arm"] != arm or v["input"] != arm:
                raise ValueError("Wrong arm")
            g = shape([t[0] for t in u["steps"]])
            info = {
                "input": arm,
                "family": u["family"],
                "source": stamp,
                "reference": ga["files"][name],
                "pred": gb["files"][name],
                **{m: metrics(g, v[m]) for m in ARMS},
            }
            dest = out / name
            if not first and i <= width:
                if digest(dest) != pilot["files"][name] or info != read(dest):
                    raise ValueError("Changed pilot")
            else:
                record_json(dest, info)
            files[name] = digest(dest)
            items.append(info)
        print(arm, len(items), flush=True)
    if len(files) != len(gb["files"]):
        raise ValueError("Dropped predictions")
    finish(out, part, files, tables(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "pred", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
