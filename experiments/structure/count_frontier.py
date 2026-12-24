"""Generate the best complete image plan at each of four distinct stitch counts."""

import argparse
import heapq
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT
from score_anonymous_beam import shape

from experiments.structure import audit_novel_counts as old
from experiments.structure import degree_coverage as dc
from experiments.structure import draw_novel_counts as model

SPEC = Path("docs/count-frontier.md")
STUDY = "count_frontier_checked"
ARCHIVES = {
    "edge_budget_plans": dc.PLANS,
    "degree_coverage/predict": "97341b795ba6b7b5e63e443a8aed1844adb3610a6d22421ecab7f60096b71cb3",
}


def distinct(first, query, maximum=LIMIT // 2, width=4):
    """Split disjoint integer intervals only after emitting their cheapest count."""
    n, score, _ = first
    if not 1 <= n <= maximum or width < 1 or not np.isfinite(score):
        raise ValueError("Invalid initial plan")
    history = []
    selected = [first]
    queue = []
    lo, hi = 1, maximum
    while len(selected) < width:
        for a, b in ((lo, n - 1), (n + 1, hi)):
            if a > b:
                continue
            reply, status = query(a, b, score)
            entry = {"lo": a, "hi": b, "status": status}
            history.append(entry)
            if status in ("node_limit", "solution_limit"):
                return selected, history, status
            if status == "exhausted":
                continue
            if status is not None:
                raise ValueError("Unexpected solver status")
            count, cost, _ = reply
            if not (a <= count <= b and np.isfinite(cost) and cost >= score - 1e-5):
                raise ValueError("Inconsistent interval optimum")
            entry.update(count=count, cost=cost)
            heapq.heappush(queue, (cost, a, b, reply))
        if not queue:
            return selected, history, "exhausted"
        _, lo, hi, take = heapq.heappop(queue)
        n, score, _ = take
        selected.append(take)
    return selected, history, "width"


def checked_path(search, ids, fine, broad):
    p = search.unpack(ids, fine, broad)
    count = len(shape(p["actions"])[1])
    if count != int(search.classes[ids][~search.is_panel[ids]].sum()):
        raise ValueError("Stitch count row drift")
    return count, p["fine"], p


def generate(search, z, original):
    fine, broad = search.costs(z)
    initial = []
    for item in original:
        ids = search.offsets[:-1] + np.array(item["picks"])
        n, cost, p = checked_path(search, ids, fine, broad)
        if p["actions"] != item["actions"] or abs(cost - item["fine"]) > 1e-5:
            raise ValueError("Different original costs or actions")
        initial.append((n, cost, p))
    restricted = copy(search)
    restricted.lo = search.lo.copy()
    restricted.hi = search.hi.copy()
    row = search.start - 1
    if (
        search.lo[row] != 1
        or not np.isposinf(search.hi[row])
        or not np.array_equal(
            search.A.getrow(row).toarray().ravel(),
            np.where(search.is_panel, 0, search.classes),
        )
    ):
        raise ValueError("Wrong count row")
    # A zero no-good row is vacuous and preserves the original search interface.
    masks = [np.zeros_like(fine, dtype=bool)]

    def query(lo, hi, lower):
        restricted.lo[row] = lo
        restricted.hi[row] = hi
        try:
            ids, err = restricted.next_plan(fine, masks, lower)
        except RuntimeError as exc:
            if "HiGHS Status 16: Solution limit reached" not in str(exc):
                raise
            return None, "solution_limit"
        if err:
            return None, err
        return checked_path(search, ids, fine, broad), None

    selected, history, stop = distinct(initial[0], query)
    verify(selected, history, initial)
    return selected, history, stop


def verify(selected, history, initial):
    known = [(n, c) for n, c, _ in initial + selected] + [
        (r["count"], r["cost"]) for r in history if r["status"] is None
    ]
    seen = set()
    for n, c, _ in selected:
        if n in seen or any(u not in seen and w < c - 1e-5 for u, w in known):
            raise ValueError("Better known alternative")
        seen.add(n)
    for r in history:
        for n, c in known:
            if r["lo"] <= n <= r["hi"] and (
                r["status"] == "exhausted"
                or (r["status"] is None and r["cost"] > c + 1e-5)
            ):
                raise ValueError("Interval certificate violated")


def resume(path, source, rank, sig):
    data = old.read(path)
    if data.pop("source") != source or data["rank"] != rank or data["input"] != sig:
        raise ValueError("Invalid search checkpoint")
    return data


@torch.no_grad()
def run(features, data, serial, plain, root, paired, published, full):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    net, keys, vocab, x, cfg, _ = dc.hidden(features, data, serial, plain, root, "val")
    if cfg["paired"] != old.digest(paired / "paired.json") or len(x) != 500:
        raise ValueError("Cohort changed")
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    banks, n = dc.core.fit(g for _, _, g in dc.base.rows(paired, "program", 0, 10000))
    if n != 301662:
        raise ValueError("Training drift")
    search = dc.Search(keys, vocab)
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "helpers": model.signature(
            (
                "fit_edge_budgets",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
                "score_anonymous_beam",
                "anonymous_pattern",
            )
        ),
        "extra": [old.digest(Path(m.__file__)) for m in (dc, dc.core, dc.base)],
        "paired": cfg["paired"],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed inputs")
    source = old.digest(out / "protocol.json")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            dest = out / f"case_{i:03d}.json"
            if part == "all" and not published and dest.is_file():
                rows.append(resume(dest, source, i, sig))
                continue
            entry, prev = [old.checked(p, idx, i) for p, idx in arc]
            if (
                prev["plan"] != sig[0]
                or entry["pick"]["joint"] != 0
                or len(entry["candidates"]) != 4
            ):
                raise ValueError("Wrong image")
            selected, history, stop = generate(search, z[i - 1], entry["candidates"])
            items = []
            for count, _, c in selected:
                g = dc.core.restore(keys, vocab, c)
                q = dc.core.decisions(g, banks)
                if len(g["stitches"]) != count:
                    raise ValueError("Incorrect compilation")
                items.append({"candidate": c, "plan": q})
            if (
                json.loads(dc.compact(items[0]))
                != prev["outputs"]["original"]["items"][0]
            ):
                raise ValueError("First plan changed")
            rows.append(
                {
                    "rank": i,
                    "input": sig,
                    "items": items,
                    "history": history,
                    "stop": stop,
                }
            )
            if not published:
                # Install only complete cases. Published replay always recomputes.
                tmp = dest.with_suffix(".pending")
                try:
                    old.record_json(
                        tmp, json.loads(dc.compact({"source": source, **rows[-1]}))
                    )
                    if dest.exists():
                        if resume(dest, source, i, sig) != resume(tmp, source, i, sig):
                            raise ValueError("Pilot changed")
                    else:
                        tmp.replace(dest)
                finally:
                    tmp.unlink(missing_ok=True)
            if i % 25 == 0 or n == 8 or stop != "width":
                print(i, len(history), stop, flush=True)
        model.save(out, part, rows, published)
        if not (published or full):
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "root", "paired"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
