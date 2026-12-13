"""Separate local proposal support, completed plans and final graph accuracy."""

import argparse
from pathlib import Path

from beam_prefix import choices
from contact_vocabulary import contacts
from continue_contact_images import SELECTIONS, overlap, select
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE, N
from fit_contact_images import METHODS
from measure_external_fronts import key
from predict_contact_order import SOURCES
from predict_stitch_program import digest, read, record_json
from propose_contact_images import fitted
from score_anonymous_beam import shape
from seam_fragments import signature


def score(g, target, actions):
    if not actions:
        return {
            "valid": 0,
            "panels": 0,
            "pairs": 0,
            "exact": 0,
            "local": 0,
            "shared": 0,
            "f1_ppm": 0,
        }
    candidate = shape(actions)
    h = {k for k, _ in contacts(candidate)}
    n = len(h & target)
    return {
        "valid": 1,
        "panels": int(len(g[0]) == len(candidate[0])),
        "pairs": int(len(g[1]) == len(candidate[1])),
        "exact": int(key(g) == key(candidate)),
        "local": int(bool(n)),
        "shared": n,
        "f1_ppm": round(1e6 * overlap(h, target)),
    }


def study(g, r, vocab):
    target = {k for k, _ in contacts(g)}
    seen = {i for i, k in enumerate(vocab) if k in target}
    base = r["baseline"]
    prev = choices(base)["mean"]
    old = [score(g, target, w["actions"]) for w in base]
    empty = score(g, target, None)
    results = {"beam": {"mean": old[prev] if old else empty}}
    capacity = {"beam": capacity_of(old)}
    menus = {}
    opts = {int(k): item for k, item in r["paths"].items()}
    checked = {}
    for i, u in opts.items():
        checked[i] = score(g, target, u["actions"] if u["ok"] else None)
    for m in METHODS:
        menu = r["menu"][m]
        if len(set(menu)) != 8 or len(menu) != 8:
            raise ValueError("Wrong slots")
        menus[m] = menu
        selected = r["selected"][m]
        if select(opts, menu) != selected:
            raise ValueError("Wrong winner")
        complete = [i for i in menu if opts[i]["ok"]]
        hits = set(menu) & seen
        kept = set(complete) & seen
        if any(not checked[i]["local"] for i in kept):
            raise ValueError("Dropped prefix")
        capacity[m] = {
            **capacity_of([checked[i] for i in complete]),
            "seeds": len(hits),
            "retained": len(kept),
            "has_seed": int(bool(hits)),
            "kept": int(bool(kept)),
        }
        results[m] = {s: checked.get(i, empty) for s, i in selected.items()}
    return {
        "scores": results,
        "capacity": capacity,
        "seen": sorted(seen),
        "menus": menus,
    }


def capacity_of(values):
    return {
        "filled": len(values),
        "ok": int(bool(values)),
        **{
            "any_" + k: max((v[k] for v in values), default=0)
            for k in ("panels", "pairs", "exact", "local")
        },
    }


def shifted(part, arm, m):
    xs = [set(v["menus"][m]) for v in part]
    ys = [set(v["seen"]) for v in part]
    n = len(xs)

    def total(j):
        return sum(len(y & xs[(i + j) % n]) for i, y in enumerate(ys))

    actual = total(0)
    res = []
    for kind in ("all", "cross") if arm != "internal" else ("all",):
        vals = [total(j) for j in range(1, n) if kind == "all" or j % N]
        res.append(
            {
                "support": arm,
                "method": m,
                "rotation": kind,
                "n": n,
                "distinct": len(set(map(frozenset, xs))),
                "fixed": len(set.intersection(*xs)),
                "actual": actual,
                "shifts": len(vals),
                "lo": min(vals),
                "hi": max(vals),
                "sum_shift": sum(vals),
                "at_least": sum(t >= actual for t in vals),
            }
        )
    return res


def tables(rows, first):
    scores = []
    pools = []
    moves = []
    shifts = []
    for arm in SOURCES:
        part = [r for r in rows if r["input"] == arm]
        if not first:
            for m in METHODS:
                shifts.extend(shifted(part, arm, m))
        for group in ("all",) if arm == "internal" else ("all", *FAMILIES):
            sub = [r for r in part if group == "all" or r["family"] == group]
            for m in ("beam", *METHODS):
                pre = {"support": group, "input": arm, "method": m, "n": len(sub)}
                pools.append(
                    {
                        **pre,
                        **{
                            k: sum(v["capacity"][m].get(k, 0) for v in sub)
                            for k in sub[0]["capacity"]["image"]
                        },
                    }
                )
                for s in ("mean",) if m == "beam" else SELECTIONS:
                    vals = [v["scores"][m][s] for v in sub]
                    summary = {k: sum(v[k] for v in vals) for k in vals[0]}
                    summary["f1_ppm"] = round(summary["f1_ppm"] / len(sub))
                    scores.append({**pre, "selection": s, **summary})
                    if m == "image":
                        for other in ("beam", "frequency", "nearest", "shuffled"):
                            for k in ("exact", "f1_ppm"):
                                d = [
                                    v[k]
                                    - r["scores"][other][
                                        "mean" if other == "beam" else s
                                    ][k]
                                    for v, r in zip(vals, sub, strict=True)
                                ]
                                moves.append(
                                    {
                                        **pre,
                                        "selection": s,
                                        "control": other,
                                        "metric": k,
                                        "gain": sum(z > 0 for z in d),
                                        "loss": sum(z < 0 for z in d),
                                        "tie": d.count(0),
                                        "total": sum(d),
                                    }
                                )
    return {
        "scores.csv": scores,
        "pools.csv": pools,
        "moves.csv": moves,
        **({} if first else {"shifts.csv": shifts}),
    }


def run(fit, audit, pred, full, out, first):
    part = "first" if first else "all"
    _, _, v = fitted(fit)
    vocab = list(map(bytes.fromhex, v["keys"]))
    a, b, c = [read(d / "protocol.json") for d in (audit, pred, full)]
    pa, pb = [read(d / "all/done.json") for d in (audit, pred)]
    pc = read(full / part / "done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or a["source"][1:3] != b["external"]
        or c["pred"] != digest(pred / "all/done.json")
        or c["old"] != b["old"]
        or b["fit"] != digest(fit / "all/done.json")
        or not a["paired"] == b["paired"] == c["paired"]
        or c["code"] != digest(Path(__file__).with_name("continue_contact_images.py"))
        or any(
            p["source"] != digest(d / "protocol.json")
            or m["helpers"] != signature(m["helpers"])
            for d, p, m in ((audit, pa, a), (pred, pb, b), (full, pc, c))
        )
    ):
        raise ValueError("Changed inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "contact_vocabulary",
                    "measure_external_fronts",
                    "score_anonymous_beam",
                    "continue_contact_images",
                )
            ),
            "audit": digest(audit / "all/done.json"),
            "full": pc["source"],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    items = []
    files = {}
    for arm in SOURCES:
        step = 8 if arm == "internal" else N
        for i in range(1, (step if first else N * SAMPLE) + 1):
            name = f"{arm}_{i:03d}.json"
            vals = []
            for d, proof in ((audit, pa), (pred, pb), (full, pc)):
                path = d / name
                if digest(path) != proof["files"][name]:
                    raise ValueError("Stale row")
                row = read(path)
                if (
                    row["rank"] != i
                    or row["source"] != proof["source"]
                    or row.get("arm", row.get("input")) != arm
                ):
                    raise ValueError("Unpaired")
                vals.append(row)
            t, p, r = vals
            if any(r["menu"][m] != p["picks"][m][:8] for m in METHODS):
                raise ValueError("Different starts")
            g = shape([z[0] for z in t["steps"]])
            result = study(g, r, vocab)
            row = {
                "input": arm,
                "family": t["family"],
                "source": stamp,
                "blind": pc["files"][name],
                "target": pa["files"][name],
                **result,
            }
            dest = out / name
            if not first and i <= step:
                if digest(dest) != pilot["files"][name] or row != read(dest):
                    raise ValueError("Changed pilot")
            else:
                record_json(dest, row)
            items.append(row)
            files[name] = digest(dest)
        print(arm, len(items), flush=True)
    if len(files) != len(pc["files"]):
        raise ValueError("Missing cases")
    finish(out, part, files, tables(items, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "audit", "pred", "full", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
