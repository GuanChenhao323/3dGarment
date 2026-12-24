"""Verify the signed cost and reach minima from canonical rooted transition tables."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from seam_reach import bound, locked

from experiments.structure import signed_panel_reach as study

old = study.old
base = old.base
rule = old.rule
MODES = ("order", "rules", "length", "both", "length0", "both0", "length10", "both10")


def costs(table):
    ans = np.zeros(len(MODES))
    for block in table:
        for k, x in enumerate(block):
            # A single inadmissible pair is more expensive than every finite edge combined.
            safe = np.where(np.isfinite(x), x, 0.0)
            i, j = linear_sum_assignment(np.where(np.isfinite(x), x, safe.sum() + 1))
            ans[k] += x[i, j].sum()
    return dict(zip(MODES, ans, strict=True))


def enumerate_blocks(a, b, prices, checker):
    src, dst = (old.bench.components(old.packed(z)) for z in (a, b))
    if set(src) != set(dst):
        raise ValueError("Different components")
    for key, group in src.items():
        n = len(group)
        if len(dst[key]) != n:
            raise ValueError("Different multiplicity")
        block = np.full((len(MODES), n, n), np.inf)
        for i, roots in enumerate(group):
            for j, orders in enumerate(dst[key]):
                for y in orders:
                    panels = {}
                    m = {}
                    for (u, k), (v, l) in zip(roots[0], y, strict=True):
                        if panels.setdefault(u, v) != v:
                            raise ValueError("Split mapping")
                        if a[0][u]:
                            m[a[0][u][k]] = b[0][v][l]
                    value = sum(prices[x, z] for x, z in panels.items())
                    valid = checker(m)
                    for t, ok in enumerate(valid):
                        if ok:
                            block[t, i, j] = min(block[t, i, j], value)
        yield block


def check(raw, final, ops, target, prior, now):
    gt, decl = target
    labels = rule.expected(gt, decl)
    a, b = old.graph.system(raw), old.graph.system(gt)
    left, right = [old.metrics._geoms(x, 2.0, "centroid") for x in (raw, gt)]
    prices = {
        (u.name, v.name): old.metrics.chamfer_2d(u.samples, v.samples)
        for u in left
        for v in right
    }
    pins = locked(raw)
    cmd = {rule.pair(*op[1:3]): op for op in ops}
    memo = {}

    def checker(mapping):
        flags = np.ones(4, dtype=bool)
        for u, w in mapping.items():
            v = a[2][u][0]
            if u > v:
                continue
            other = mapping[v]
            key = (u, v, w, other)
            if key not in memo:
                kind, donor, r, length = labels[rule.pair(w, other)]
                x, y = (u, v) if donor == w else (v, u)
                op = [kind, x, y, r]
                proposal = cmd[rule.pair(u, v)]
                matched = kind == proposal[0] and (
                    kind == "seam_equal"
                    or (
                        tuple(proposal[1]) == x
                        and abs(proposal[3] - r) * length <= 3 * (r + (kind == "ease"))
                    )
                )
                memo[key] = (
                    matched,
                    base.residual(final, op) <= 3,
                    base.residual(raw, op) <= 3.000001,
                    bound(raw, op, pins) <= 3.000001,
                )
            flags &= memo[key]
        yes, f, r, h = flags
        return True, yes, f, yes and f, r, yes and r, h, yes and h

    best = costs(enumerate_blocks(a, b, prices, checker))
    for k, x in best.items():
        if k in old.MODES:
            original = prior["minima"][k]
            expected = original["excess"] + prior["base"] if original else None
        else:
            original = now["plans"][k]
            expected = original["cost"] if original else None
        if (expected is None) != bool(np.isinf(x)) or (
            expected is not None and abs(expected - x) > old.bench.EPS
        ):
            raise ValueError(f"Optimum mismatch {k}: {expected} / {x}")
    if now["trial"] and "failed" not in now["trial"]:
        t = now["trial"]
        y = raw.copy()
        for panel, item in y.panels.items():
            item.vertices[:] = t["vertices"][panel]
            item.sync_edges()
        if (
            abs(base.displacement(raw, y) - t["motion"]) > 1e-8
            or t["motion"] > 10.00001
        ):
            raise ValueError("Displacement changed")
        plan = now["plans"]["length10"]
        links = {tuple(i): tuple(j) for i, j in plan["map"]}
        if not old.graph.signed(a, b, plan["panels"], links):
            raise ValueError("Wrong witness")
        if base.compact(study.transfer(raw, labels, links)) != base.compact(
            plan["ops"]
        ):
            raise ValueError("Wrong declarations")
        for k, z in (("raw", raw), ("generated", final), ("supplied", y)):
            if t[k] != sum(base.residual(z, op) > 3 for op in plan["ops"]):
                raise ValueError("Wrong pass")
        _, info = base.intent_transfer(y, *target)
        if base.compact(info["per_stitch"]) != base.compact(t["post"]):
            raise ValueError("Rematch drift")
        pp = {x: y for x, y, _ in info["matching"]["pairs"]}
        mapping, wrong, n = old.evaluator.signed.address(y, gt, t["post"])
        if (
            int(n == len(ops)) != t["complete"]
            or int(pp == plan["panels"] and mapping == links and not wrong) != t["same"]
        ):
            raise ValueError("Mismatch in success criteria")


def run(val, adr, refs, root, receipt):
    base.private(root)
    archive = {study.STUDY: receipt, old.STUDY: study.SOURCE, **old.ARCHIVES}
    files = {k: study.p.src.bind(root / k, h) for k, h in archive.items()}
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    for m in (study, old, old.prev):
        meta = read(root / m.STUDY / "protocol.json")
        first = read(root / m.STUDY / "first/done.json")
        if (
            meta["code"] != digest(Path(m.__file__))
            or meta["spec"] != digest(m.SPEC)
            or any(files[m.STUDY][k] != v for k, v in first["files"].items())
        ):
            raise ValueError("Different protocol")
    if hashes != read(root / old.STUDY / "protocol.json")["sources"]:
        raise ValueError("Different generator")
    rows = {k: [] for k in (study.STUDY, old.STUDY, old.prev.STUDY)}
    checked = 0
    for i in range(1, 501):
        key = f"case_{i:03d}.json"
        data = {k: base.archive(root / k, v, i) for k, v in files.items()}
        for k, values in rows.items():
            values.append(data[k])
        prior = data[old.STUDY]
        now = data[study.STUDY]
        draw, _, sig = get(i)
        if (
            now["input"] != files[old.STUDY][key]
            or prior["input"] != [files[k][key] for k in old.ARCHIVES]
            or data[old.prev.sensitivity.STUDY]["input"][2:]
            != [sig["grade8"], sig["draw8"]]
            or cases[i - 1]["design_id"] != truth[i - 1]["design_id"]
        ):
            raise ValueError("Different pairing")
        for arm in old.ARMS:
            if not prior[arm]:
                if now[arm]:
                    raise ValueError("Wrong selection")
                continue
            raw = base.parse_output(texts[arm][i - 1], arm)[0]
            final, ops = base.reconstruct(
                raw,
                draw["drawings"][arm]["variants"],
                "emitted" if arm == "program" else "procedure",
            )
            if arm == "program":
                guard = data[study.p.STUDY]["methods"]["emitted"]
                sel = (
                    guard["least"]
                    if guard["trigger"]
                    else data[study.p.parent.STUDY]["methods"]["emitted"]
                )
                final = study.p.proj.restore(
                    raw, final, {tuple(k) for k in sel["keep"]}
                )
            check(raw, final, ops, base.reference(truth[i - 1]), prior[arm], now[arm])
            checked += 1
        if i % 100 == 0:
            print(i, checked, flush=True)
    if checked != 371:
        raise ValueError("Wrong population")
    for m in (study, old, old.prev):
        for name, table in m.tables(rows[m.STUDY]).items():
            if (
                render(table) != (root / m.STUDY / "all" / name).read_bytes()
                or render(table) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Aggregate drift")
            print(name, len(table))
    print("cost checks", checked * len(MODES))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("receipt")
    run(**vars(cli.parse_args()))
