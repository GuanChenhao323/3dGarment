"""Identify when a fixed ratio can stand in for the reference at 3 mm."""

import argparse
import hashlib
import json
from pathlib import Path

from score_rule_recovery import score

from experiments.structure import screen_projected_closure as screen
from sewable.gen.stitch_program import compact, expand

prior = screen.prior
old = screen.old
base = prior.base
model = screen.model
STUDY = "gather_separation"
SPEC = Path("docs/gather-separation.md")
ARCHIVES = {
    prior.STUDY: screen.ORIGINAL,
    "image_closure/drawings": screen.src.ARCHIVES["image_closure/drawings"],
    "draw": screen.src.ARCHIVES["draw"],
    "gather_opportunity": "e875419ce7f4d97abf615b60160b2ca04a68590fb8542d3a67ed4b4a05ccb713",
}
GROUPS = ("none", "separated", "equality_only", "overlap")
STAGES = ("order", "located", "sites", "sides", "amounts", "combined")


def disjoint(r, c, y):
    return abs(r - c) * y > 3 * (r + c) + 1e-9


def demand(pairs):
    if not pairs:
        return "none"
    if any(disjoint(r, 1.1, y) for r, y in pairs):
        return "separated"
    if any(disjoint(r, 1.0, y) for r, y in pairs):
        return "equality_only"
    return "overlap"


def recovery(obj, rules, m, truth):
    links = []
    for i, (a, b, _) in enumerate(obj["stitches"]):
        u, v = m[tuple(a)], m[tuple(b)]
        links.append(
            {
                "stitch": i,
                "gt": [u, v],
                "source": "gt_match",
                "type": truth[base.pair(u, v)][0],
            }
        )
    z = score(truth, obj["stitches"], expand(obj, rules), links)
    g = z["gather"]
    if not z["all"]["complete"]:
        raise ValueError("Incomplete assigned addresses")
    sites = g["target"] == g["kind"] == g["pred"]
    sides = sites and g["target"] == g["side"]
    amounts = sides and g["target"] == g["three"]
    if g["target"] and amounts != z["all"]["full_gathers"]:
        raise ValueError("Changed definition")
    return {"sites": int(sites), "sides": int(sides), "amounts": int(amounts)}


def excludes(lengths, c):
    return int(any(base.seam_line_residual("gather", x, y, c) > 3 for x, y in lengths))


def alternatives(drawing, m, truth):
    p = screen.src.radius.geometry(drawing)
    lengths = []
    for s in p.stitches:
        a, b = s.a, s.b
        k, donor, r, _ = truth[base.pair(m[a], m[b])]
        if m[b] == donor:
            a, b = b, a
        x, y = p.edge(a).length(), p.edge(b).length()
        if m[a] != donor or base.seam_line_residual(k, x, y, r) > 3:
            raise ValueError("Changed pass")
        if k == "gather":
            lengths.append((x, y))
    return excludes(lengths, 1.1), excludes(lengths, 1.0)


def evaluate(items, sig, ref):
    loc, drawings, raw, neutral = items
    predicted = drawings["drawings"]["predicted"]
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    if (
        loc["input"][0] != sig[1]
        or neutral["input"][2] != sig[2]
        or entry["drawing"] != predicted
    ):
        raise ValueError("Unpaired sources")
    graph = old.structure(json.loads(ref["geometry_text"]))
    full = hashlib.sha256(compact(prior.contour_key(*graph)).encode()).hexdigest()
    reduced = compact(prior.contour_key(*prior.reduced(graph)[0]))
    if full != neutral["contour"] or reduced != compact(loc["key"]):
        raise ValueError("Different target structure")
    truth = base.expected(*base.reference(ref))
    pairs = [(r, y) for k, _, r, y in truth.values() if k == "gather"]
    if len(pairs) != neutral["sites"]:
        raise ValueError("Missing gather")
    scores = loc["scores"]
    z = {
        "contour": full,
        "order_key": reduced,
        "group": demand(pairs),
        "neutral": neutral["late"] - neutral["equal"],
        "order": int(bool(scores)),
        **dict.fromkeys(
            (
                "free",
                "located",
                "sites",
                "sides",
                "amounts",
                "predicted",
                "equal",
                "exclude_fixed",
                "exclude_equal",
            ),
            0,
        ),
    }
    if scores:
        m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
        z.update(recovery(predicted["geometry"], entry["rules"], m, truth))
        for name in ("predicted", "equal"):
            z[name] = prior.credit(scores[name], "over", 20)
        z["free"] = int(scores["free"]["rms"] <= 20.00000001)
        z["located"] = int(scores["predicted"]["rms"] <= 20.00000001)
        if z["predicted"] and not z["equal"]:
            z["exclude_fixed"], z["exclude_equal"] = alternatives(predicted, m, truth)
    z["delta"] = z["predicted"] - z["equal"]
    return z


def funnel(seq):
    remaining = seq
    counts = {}
    for k in STAGES:
        key = "predicted" if k == "combined" else k
        hit = [r for r in remaining if r[key]]
        counts[k + "_lost"] = len(remaining) - len(hit)
        remaining = hit
    counts["pass_all"] = len(remaining)
    return counts


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    totals = []
    stages = []
    cross = []
    for g in ("all", *GROUPS):
        seq = [r for r in rows if g == "all" or r["group"] == g]
        win = [r for r in seq if r["delta"] == 1]
        record = {
            "group": g,
            "n": len(seq),
            **{
                k: sum(r[k] for r in seq)
                for k in (
                    "order",
                    "free",
                    "located",
                    "sites",
                    "sides",
                    "amounts",
                    "predicted",
                    "equal",
                    "exclude_fixed",
                    "exclude_equal",
                )
            },
            "gain": len(win),
            "loss": sum(r["delta"] < 0 for r in seq),
            "win_gathers_correct": sum(r["amounts"] for r in win),
            "win_correct_excludes_fixed": sum(
                r["amounts"] * r["exclude_fixed"] for r in win
            ),
        }
        totals.append(record)
        if g == "all" and [
            record[k]
            for k in ("order", "free", "located", "predicted", "equal", "gain", "loss")
        ] != [301, 87, 84, 60, 38, 23, 1]:
            raise ValueError("Initial totals changed")
        flow = funnel(seq)
        stages.append({"group": g, "n": len(seq), **flow})
        for d in (-1, 0, 1):
            for v in (-1, 0, 1):
                cross.append(
                    {
                        "group": g,
                        "screen_delta": d,
                        "neutral_delta": v,
                        "n": sum(r["delta"] == d and r["neutral"] == v for r in seq),
                    }
                )
    x = [[r["delta"], r["neutral"]] for r in rows]
    if [sum(r["neutral"] == d for r in rows) for d in (1, -1)] != [22, 1]:
        raise ValueError("Different neutral contrast")
    clusters = []
    for k, n in (("contour", 325), ("order_key", 262)):
        values = prior.cluster([r[k] for r in rows], x)
        for name, z in zip(("screen", "neutral"), values, strict=True):
            if z["groups"] != n:
                raise ValueError("Wrong cluster partition")
            clusters.append({"grouping": k, "endpoint": name, **z})
    stage = next(r for r in stages if r["group"] == "separated")
    a = stage["order_lost"] + stage["located_lost"]
    b = sum(stage[k + "_lost"] for k in ("sites", "sides", "amounts"))
    return {
        "gather_separation_counts.csv": totals,
        "gather_separation_flow.csv": stages,
        "gather_separation_overlap.csv": cross,
        "gather_separation_groups.csv": clusters,
        "gather_separation_gate.csv": [
            {"before": a, "command": b, "geometry_first": int(a > b)}
        ],
    }


def run(root, paired, refs, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    tag = old.read(root / prior.STUDY / "protocol.json")
    if tag["refs"] != old.digest(refs) or tag["paired"] != old.digest(
        paired / "paired.json"
    ):
        raise ValueError("Different references")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "refs": tag["refs"],
        "paired": tag["paired"],
        "modules": [old.digest(Path(m.__file__)) for m in (prior, screen, base, model)],
        "helpers": model.signature(
            (
                "cluster_plan_rules",
                "score_rule_recovery",
                "ordered_maps",
                "stitch_topology",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
