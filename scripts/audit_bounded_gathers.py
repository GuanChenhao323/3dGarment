"""Group verified changes by independent topology and replay each lost solution."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from score_bounded_gathers import check_item, locked
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact

PAIRS = (("program", "equal"), ("measured", "equal"), ("program", "measured"))


def sign_flip(weights):
    """Two-sided paired randomization with one sign shared by each topology."""
    dist = Counter({0: 1})
    for w in weights:
        if not w:
            continue
        new = Counter()
        for k, v in dist.items():
            new[k + w] += v
            new[k - w] += v
        dist = new
    total = abs(sum(weights))
    return Fraction(
        sum(v for k, v in dist.items() if abs(k) >= total), sum(dist.values())
    )


def summarize(rows):
    counts = []
    events = []
    for a, b in PAIRS:
        group = defaultdict(int)
        for x in rows:
            group[x["cluster"]] += x[a] - x[b]
        s = list(group.values())
        counts.append(
            {
                "method": a,
                "control": b,
                "n": len(rows),
                "clusters": len(group),
                "positive": sum(t > 0 for t in s),
                "negative": sum(t < 0 for t in s),
                "delta": sum(s),
                "largest": max(s),
                "without_largest": sum(s) - max(s),
                "cluster_p_ppm": round(1e6 * sign_flip(s)),
            }
        )
        for win, lose in ((a, b), (b, a)):
            g = [x for x in rows if x[win] and not x[lose]]
            nums = Counter(x["cluster"] for x in g)
            events.append(
                dict(
                    method=win,
                    control=lose,
                    n=len(g),
                    clusters=len(nums),
                    largest=max(nums.values(), default=0),
                    unseen=sum(x["unseen"] for x in g),
                    exact=sum(x["exact"] for x in g),
                    has_gather=sum(x["gather"] for x in g),
                    only_gather_failure=sum(
                        set(x["bad"][lose]) == {"gather"} for x in g
                    ),
                    passes_directed=sum(not x["bad"][lose] for x in g),
                    **{
                        k: sum(x["bad"][lose].count(k) for x in g)
                        for k in ("gather", "ease", "seam_equal")
                    },
                )
            )
    return counts, events


def replay(p, m, d, old, ops, score):
    ev = d["paths"][m] if m in d["paths"] else old["paths"][d["reuse"].get(m, m)]
    if ev["status"] != "ok" or not score["valid"] or not score["complete"]:
        raise ValueError("Cannot replay discordant design")
    q = restore(p, **ev["step"])
    bad = [t[0] for t in ops if residual(q, t) > 3]
    if len(bad) != score["over"] or bool(bad) == bool(score["directed"]):
        raise ValueError("Reference replay mismatch")
    return bad


def run(paired, refs, serial, original, pred, baseline, archive, draws, gate, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    from score_serial_plain import sources

    cases, keys, pairs, unseen = sources(paired, refs, serial, original, pred)
    protocol = read(gate / "protocol.json")
    if (
        len(cases) != 500
        or protocol["code"]
        != digest(Path(__file__).with_name("score_bounded_gathers.py"))
        or protocol["draws"] != digest(draws / "protocol.json")
        or protocol["archives"][0] != digest(archive / "solve/all/done.json")
        or read(archive / "protocol.json")["baseline"]
        != digest(baseline / "protocol.json")
        or protocol["helpers"] != signature(protocol["helpers"])
    ):
        raise ValueError("Changed experiment")
    files = locked(gate / "solve", "all", digest(gate / "protocol.json"), 500)
    rows = []
    ids = {}
    for i, (ref, (d, _)) in enumerate(zip(cases, pairs, strict=True), 1):
        name = f"case_{i:03d}.json"
        item = read(gate / "solve" / name)
        key = contour_key(*structure(json.loads(ref["geometry_text"])))
        if (
            digest(gate / "solve" / name) != files[name]
            or not i == d["rank"] == item["rank"]
            or not item["unseen"] == unseen[i - 1] == int(key not in keys)
        ):
            raise ValueError("Unpaired cases")
        check_item(item, None)
        v = {k: item[k]["verified"] for k in ("program", "measured", "equal")}
        row = dict(
            rank=i, cluster=ids.setdefault(key, len(ids)), unseen=item["unseen"], **v
        )
        if len(set(v.values())) > 1:
            paths = [draws / name, archive / "solve" / name, baseline / name]
            if [digest(f) for f in paths] != item["source"]:
                raise ValueError("Wrong predictions")
            draw, old, base = map(read, paths)
            tr = base["paths"]["trace"]
            ops = tr["oracle"]
            p = parse_output(compact(d["geometry"]), "geometry")[0]
            if len(ops) != len(p.stitches) or not base["plain"]["raw"]["complete"]:
                raise ValueError("Incomplete transfer")
            row.update(
                exact=base["plain"]["raw"]["exact"],
                gather=int(any(t[0] == "gather" for t in ops)),
                bad={m: replay(p, m, draw, old, ops, item[m]) for m in v},
            )
        rows.append(row)
    counts, events = summarize(rows)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "gate": digest(gate / "solve/all/done.json"),
            "rows": rows,
        },
    )
    write(out / "clusters.csv", counts)
    write(out / "events.csv", events)
    print("complete", len(rows), len(counts), len(events), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "serial",
        "original",
        "pred",
        "baseline",
        "archive",
        "draws",
        "gate",
        "out",
    ):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
