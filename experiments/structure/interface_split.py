"""Audit interface subdivision and structural coverage on archived image plans."""

import argparse
import json
from pathlib import Path

from rank_seam_probability import PLANS
from select_graph_ridge import ORDER
from stitch_topology import contour_key

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_graph_vote as vote
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_shared_budget as grade

SPEC = Path("docs/interface-split.md")
STUDY = "interface_split"
ARCHIVES = {
    grade.STUDY: "0fed6d4d2f357ddfe0be4cde05fd1f8726dc3a5a1b6a14e456d42c6685e5ec98",
    "audit_vector_correspondence": grade.BASE["audit_vector_correspondence"],
    "edge_budget_plans": PLANS,
    **{
        k: vote.ARCHIVES[k]
        for k in ("plans", "typed_draw", "typed_repeat_draw", "graph_ridge")
    },
}
FIELDS = (
    "panels",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "collapsed",
    "exact",
    "interfaces",
    "fixed_free",
)
GROUPS = (("all", 500), ("miss", 159), ("same", 79), ("unseen", 111), ("novel", 42))
BANKS = ("joint", "vote", "four", "nine", "union")


def contract(data):
    """Keep a cyclic block of ports iff both directed boundary walks agree."""
    sizes, seams = data
    contour_key(*data)
    mate = {}
    for a, b, f in seams:
        mate[a] = (b, f)
        mate[b] = (a, f)

    def step(v, d):
        p, i = v
        return (p, (i + d) % sizes[p])

    def follows(a):
        if a not in mate:
            return False
        b, f = mate[a]
        return a[0] != b[0] and mate.get(step(a, 1)) == (step(b, -1 if f else 1), f)

    keys = {}
    counts = {}
    for p, n in sizes.items():
        start = next((i for i in range(n) if not follows(step((p, i), -1))), 0)
        index = 0
        for j in range(n):
            edge = (p, (j + start) % n)
            if j and not follows(step(edge, -1)):
                index += 1
            keys[edge] = (p, index)
        counts[p] = index + 1
    seen = {}
    out = []
    for a, b, f in seams:
        x, y = keys[a], keys[b]
        if x in seen or y in seen:
            if seen.get(x) != (y, f) or seen.get(y) != (x, f):
                raise ValueError("Asymmetric contraction")
            continue
        seen[x] = (y, f)
        seen[y] = (x, f)
        out.append((x, y, f))
    contour_key(counts, out)
    return counts, out


def score(data, target, key):
    z = old.compare(data, target)
    reduced = contract(data)
    z["interfaces"] = int(contour_key(*reduced, True) == key[0])
    z["fixed_free"] = int(contour_key(*reduced) == key[1])
    if (
        z["fixed_free"] > z["interfaces"]
        or z["interfaces"] > z["panels"]
        or z["collapsed"] > z["interfaces"]
    ):
        raise ValueError("Contraction violates contour invariance")
    return z


def envelope(stats, counts, want):
    if len(counts) != len(stats) or not counts:
        raise ValueError("Invalid pool")
    out = {k: max(z[k] for z in stats) for k in FIELDS}
    out["below"] = int(max(counts) < want)
    out["above"] = int(min(counts) > want)
    out["bracket"] = int(min(counts) < want < max(counts) and want not in counts)
    if sum(out[k] for k in ("below", "above", "bracket", "stitches")) != 1:
        raise ValueError("Wrong count partition")
    return out


def audit(items, sig, ref):
    g, v, p, first, one, reps, choices = items
    if (
        g["input"][-1] != sig[1]
        or one["input"] != sig[3]
        or reps["input"] != sig[4]
        or choices["input"] != sig[4:6]
    ):
        raise ValueError("Wrong parents")
    four = [x["actions"] for x in p["candidates"]]
    runs = {ORDER[0][0]: one["plans"], **reps["plans"]}
    nine = [runs[s][k]["actions"] for s, k in ORDER]
    which = vote.vote(choices["cats"])
    if (
        len(four) != 4
        or len(nine) != 9
        or p["pick"]["joint"] != 0
        or four[0] != first["plans"]["joint"]["actions"]
        or four[0] != one["plans"]["joint"]["actions"]
        or which != choices["which"]["plurality"]
    ):
        raise ValueError("Changed bank")
    target = old.structure(json.loads(ref["geometry_text"]))
    want = len(target[1])
    q = contract(target)
    key = contour_key(*q, True), contour_key(*q)
    cache = {}
    for t in four + nine:
        if tuple(t) not in cache:
            data = old.shape(t)
            cache[tuple(t)] = (score(data, target, key), len(data[1]))
    z = cache[tuple(four[0])][0]
    if any(z[k] != val for k, val in v["levels"].items()) or any(
        v[k] != g[k] for k in ("novel", "unseen")
    ):
        raise ValueError("Changed labels")
    s = g["scores"]["shared"]
    miss = int(s["self_pass"] and not s["complete"] and not z["stitches"])
    pools = {
        "joint": four[:1],
        "vote": [nine[which]],
        "four": four,
        "nine": nine,
        "union": four + nine,
    }
    reports = {}
    for k, streams in pools.items():
        stats, counts = zip(*(cache[tuple(t)] for t in streams), strict=True)
        reports[k] = envelope(stats, counts, want)
    return {
        "miss": miss,
        "same": miss * z["panels"],
        "novel": v["novel"],
        "unseen": v["unseen"],
        "scores": reports,
        "streams": len(cache),
        "per_stream": [cache[tuple(t)] for t in four + nine],
        "target": want,
    }


def tables(rows):
    totals = []
    gate = []
    for label, n in GROUPS:
        sub = [r for r in rows if label == "all" or r[label]]
        if len(sub) != n:
            raise ValueError("Cohort changed")
        for k in BANKS:
            v = [r["scores"][k] for r in sub]
            s = {a: sum(r[a] for r in v) for a in v[0]}
            if label == "all":
                expected = {
                    "joint": (316, 301, 177),
                    "vote": (330, 311, 189),
                    "four": (375, 350, 209),
                }
                if (
                    k in expected
                    and tuple(s[f] for f in ("incidence", "oriented", "exact"))
                    != expected[k]
                ):
                    raise ValueError("Changed published counts " + k + " " + str(s))
            if (label, k) in (("same", "joint"), ("miss", "union")):
                f = "interfaces" if k == "joint" else "oriented"
                gate.append(
                    {
                        "group": label,
                        "bank": k,
                        "metric": f,
                        "n": n,
                        "hits": s[f],
                        "pass": int(s[f] * 2 >= n),
                    }
                )
            totals.append({"group": label, "bank": k, "n": n, **s})
    return {"interface_split_counts.csv": totals, "interface_split_gate.csv": gate}


def run(root, paired, refs, published, full):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    cohort = old.cohort(paired, refs)
    tag = old.read(root / grade.STUDY / "protocol.json")
    if tag["paired"] != old.digest(paired / "paired.json") or tag["refs"] != old.digest(
        refs
    ):
        raise ValueError("Changed cohort")
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "helpers": model.signature(
            (
                "score_prefix_beam",
                "audit_sewn_order",
                "score_anonymous_beam",
                "stitch_topology",
                "select_graph_ridge",
                "anonymous_pattern",
            )
        ),
        "vote": old.digest(Path(vote.__file__)),
        "paired": tag["paired"],
        "refs": tag["refs"],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Inputs changed")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            rows.append({"rank": i, "input": sig, **audit(items, sig, cohort[i - 1])})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)
        if not (published or full):
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
