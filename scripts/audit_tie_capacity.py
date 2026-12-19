"""Reference-only capacity of legal shared commands on fixed named matches."""

import argparse
from pathlib import Path

from audit_ordered_amounts import interval, inventory
from audit_ordered_instructions import quality
from audit_realized_graphs import named
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_bundle_axis import load_fit
from grade_tied_bundles import SEALED
from grade_typed_links import SUPPORT
from marginal_draw import seal
from operation_distance import mark
from plan_conditional_links import PILOT, private
from predict_bundle_axis import addresses
from predict_stitch_program import digest, read
from predict_tied_bundles import ALL, ARMS, SOURCES, SPEC, plans
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from tied_bundles import emit, ranges


def peak(windows, left, right):
    """A witness in the intersection of the largest closed overlap."""
    if left > right:
        raise ValueError("Impossible state")
    points = {left, *(a for a, b in windows if left <= a <= right)}
    best = max(
        ([z for z in windows if z[0] <= v <= z[1]] for v in sorted(points)), key=len
    )
    a = max([left] + [z[0] for z in best])
    b = min([right] + [z[1] for z in best])
    return len(best), a + (b - a) / 2


def capacity(labels, targets, domains, options, m):
    lo = max(domains[h, j][1] for h, j in labels.items())
    hi = min(domains[h, j][2] for h, j in labels.items())
    fixed = 0
    windows = []
    for h, t, q in targets:
        _, op, a, b = options[h, labels[h]][t]
        score = quality(mark(op), q)
        if a == b:
            fixed += int(score == 4)
        elif score >= 3:
            windows.append(interval(q))
    count, x = peak(windows, lo, hi)
    actual = sum(
        quality(mark(emit(h, labels[h], t, x, options, m)), q) == 4
        for h, t, q in targets
    )
    if actual != fixed + count:
        raise ValueError("Numerical witness failed")
    return actual


def limits(block, targets, keep, domains, options, m):
    members = block["members"]
    allowed = block["states"]

    def joint(state, rows):
        return capacity(
            dict(zip(members, state, strict=True)), rows, domains, options, m
        )

    scores = {}
    for h in members:
        rows = [z for z in targets if z[0] == h]
        scores[h] = [
            capacity({h: j}, rows, domains, options, m)
            for j in range(len(m["bank"][h]))
        ]
    chosen = [j for j, _ in block["choices"]["tied"]]
    if chosen not in allowed:
        raise ValueError("Out of domain")

    def separate(state):
        return sum(scores[h][j] for h, j in zip(members, state, strict=True))

    caps = {
        "free": sum(max(s) for s in scores.values()),
        "mask": sum(
            max(scores[h][j] for j in labels)
            for h, labels in zip(members, zip(*allowed, strict=True), strict=True)
        ),
        "state": max(map(separate, allowed)),
        "shared": max(joint(s, targets) for s in allowed),
        "scalar": joint(chosen, targets),
        "retain": max(joint(s, keep) for s in allowed),
    }
    if (
        not caps["free"]
        >= caps["mask"]
        >= caps["state"]
        >= caps["shared"]
        >= max(caps["scalar"], caps["retain"])
    ):
        raise ValueError("Nonmonotone constraints")
    return caps


def evaluate(truth, plan, r, original, groups, grade, m, options, domains):
    slots = addresses({**plan, "operations": original}, m)
    ref = {}
    for i, (a, b, _) in enumerate(named(plan)[1]):
        if pair(a, b) in truth:
            k, d, v, leng = truth[pair(a, b)]
            ref[i] = (k, d == a, v, leng)
    old, new = (
        {i for i, q in ref.items() if quality(mark(r["codes"][name][i]), q) == 4}
        for name in ("independent", "tied")
    )
    if any(
        len(hits) != grade[name]["three"] or len(ref) != grade[name]["match"]
        for name, hits in (("independent", old), ("tied", new))
    ):
        raise ValueError("Archived totals differ")
    result = {
        "target": len(truth),
        "pred": len(slots),
        "matched": len(ref),
        "before": len(old),
        "after": len(new),
        "gain": len(new - old),
        "loss": len(old - new),
        "groups": len(r["groups"]),
        "linked": 0,
        "found": 0,
        "base": 0,
        "tied": 0,
        "complete": 0,
        "base_all": 0,
        "tied_all": 0,
        "possible": 0,
        "free": 0,
        "mask": 0,
        "state": 0,
        "shared": 0,
        "scalar": 0,
        "retain": 0,
    }
    covered = set()
    for idx in r["groups"]:
        g = groups[idx]
        loc = {i for i, (h, _, t) in enumerate(slots) if h in g["members"]}
        if not loc or loc & covered:
            raise ValueError("Invalid groups")
        covered.update(loc)

        def rows(use, loc=loc):
            return [(slots[i][0], slots[i][2], ref[i]) for i in sorted(loc & use)]

        caps = limits(g, rows(ref.keys()), rows(old), domains, options, m)
        if not (
            len(loc & old) >= caps["retain"] >= len(loc & old & new)
            and caps["free"] >= len(loc & old)
            and caps["scalar"] >= len(loc & new)
        ):
            raise ValueError("Lost feasible prediction")
        for k, v in caps.items():
            result[k] += v
        result["linked"] += len(loc)
        result["found"] += len(loc & ref.keys())
        result["base"] += len(loc & old)
        result["tied"] += len(loc & new)
        result["complete"] += int(loc <= ref.keys())
        result["base_all"] += int(loc <= old)
        result["tied_all"] += int(loc <= new)
        result["possible"] += int(len(loc) == caps["shared"])
    if any(
        r["codes"]["independent"][i] != r["codes"]["tied"][i]
        for i in set(range(len(slots))) - covered
    ):
        raise ValueError("Intervention outside linked group")
    result["forced"] = result["base"] - result["retain"]
    result["preservable"] = int(result["forced"] == 0)
    result["changed"] = int(bool(old - new))
    return result


def tables(rows, first):
    scores = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Wrong denominators")
        if g:
            for arm in ARMS:
                for s in ALL:
                    k = arm + "_" + s
                    values = [r["results"][k] for r in g]
                    scores.append(
                        dict(
                            support=tag,
                            plan=k,
                            n=len(g),
                            **{f: sum(v[f] for v in values) for f in values[0]},
                        )
                    )
    return {"tiecap_scores.csv": scores}


def run(root, paired, refs, data, first, published):
    private(root)
    sources = {
        **SOURCES,
        "tied_predictions": "predict_tied_bundles",
        "interval_grade": "grade_interval_neighbors",
        "tied_grade": "grade_tied_bundles",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in sources}
    p = src["tied_predictions"][0]
    b = src["interval_grade"][0]
    if (
        hashes["tied_predictions"] != SEALED
        or p["spec"] != digest(SPEC)
        or any(not hashes[k] == p["origin"][k] == b["inputs"][k] for k in SOURCES)
        or not digest(paired / "paired.json") == p["paired"] == b["paired"]
        or digest(refs) != b["refs"]
    ):
        raise ValueError("Changed archives")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(Path("docs/tie-capacity.md")),
        "inputs": hashes,
        "refs": b["refs"],
        "paired": b["paired"],
        "helpers": signature(
            (
                *sources.values(),
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "stitch_topology",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "audit_ordered_amounts",
                "operation_distance",
                "predict_bundle_axis",
                "fit_bundle_axis",
                "tied_bundles",
                "marginal_draw",
            )
        ),
    }
    if (
        hashes["tied_grade"]
        != "8179600093ff053f5c6eafd68cd010b4cf2e07ade11281a7475810008e9769a8"
    ):
        raise ValueError("Changed baseline")
    m = read(root / "typed_fit/all/done.json")
    options = inventory(m, load_fit(root, data, {"paired": p["paired"]}))
    domains = ranges(options, m)
    meta["axis"] = digest(root / "axis_fit/full.json")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        a, c, orig, pred, old, prior = [
            checked(root / k, f, i) for k, (_, f) in src.items()
        ]
        if any(not pred["input"][k] == ids[k] == old["input"][k] for k in SOURCES):
            raise ValueError("Changed case")
        v = plans(a, c)
        if prior["input"] != {k: v for k, v in ids.items() if k != "tied_grade"}:
            raise ValueError("Mismatched inputs")
        target = expected(*reference(truth[i - 1]))
        results = {
            k: evaluate(
                target,
                plan,
                pred["runs"][k],
                orig["runs"][k]["original"],
                pred["groups"],
                prior["results"][k]["scores"],
                m,
                options,
                domains,
            )
            for k, plan in v.items()
        }
        rows.append(
            dict(
                rank=i,
                input=ids,
                results=results,
                **{k: old[k] for k in ("unseen", "novel")},
            )
        )
    out = root / "tie_capacity"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if meta != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
