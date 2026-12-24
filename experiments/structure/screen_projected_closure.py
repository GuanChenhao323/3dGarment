"""Score archived projections at S206 addresses without any rematching."""

import argparse
from pathlib import Path

import numpy as np

from experiments.structure import project_localized_closure as src

prior = src.prior
old = src.old
model = src.model
base = prior.base
radius = src.radius
STUDY = "screen_projected_closure"
ORIGINAL = "d0217b1cf0d993766338c4f392a3a77c3fcd3f9dc3c0f943daf33f7a61765868"
PAIRS = (
    ("predicted", "equal"),
    ("predicted", "shift"),
    ("predicted", "late"),
    ("late", "late_equal"),
    ("equal", "late_equal"),
)


def endpoints(p, edges):
    return np.vstack([(p.edge(u).start, p.edge(u).end) for u in edges])


def measure(p, m, gt, truth):
    used = {u for s in p.stitches for u in (s.a, s.b)}
    if set(m) != used or len(set(m.values())) != len(used):
        raise ValueError("Wrong address coverage")
    bad = 0
    for s in p.stitches:
        a, b = s.a, s.b
        kind, donor, value, _ = truth[base.pair(m[a], m[b])]
        if m[b] == donor:
            a, b = b, a
        if m[a] != donor:
            raise ValueError("Wrong direction")
        err = base.seam_line_residual(
            kind, p.edge(a).length(), p.edge(b).length(), value
        )
        if not np.isfinite(err):
            raise ValueError("Nonfinite residual")
        bad += int(err > 3)
    total = 0.0
    for panel in p.panels:
        edges = [u for u in m if u[0] == panel]
        if edges:
            delta = prior.rigid.fit(
                endpoints(p, edges), endpoints(gt, [m[u] for u in edges])
            )[2]
            total += float(np.sum(delta**2))
    return {
        "cut": int(bool(base.failures(p))),
        "rms": float(np.sqrt(total / (2 * len(m)))),
        "bad": bad,
    }


def check(v, original):
    if (
        v["cut"] != original["cut"]
        or v["bad"] != original["over"]["bad"]
        or abs(v["rms"] - original["rms"]) > 1e-6
    ):
        raise ValueError("Changed initial grade")


def reconstruct(items, sig):
    receipt, *rest = items
    if receipt["input"] != sig[1:4]:
        raise ValueError("Changed archives")
    inputs, saved = src.controls(rest[:3], sig[1:4])
    return src.fill(inputs, saved, receipt=receipt)[0]


def evaluate(items, sig, ref):
    loc = items[4]
    if loc["input"][0] != sig[1]:
        raise ValueError("Changed parent")
    entries = reconstruct(items, sig)
    anchor = radius.geometry(entries["late"]["drawing"])
    initial = loc["scores"]
    if initial:
        gt, decl = base.reference(ref)
        truth = base.expected(gt, decl)
        m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
    scores = {}
    for k, e in entries.items():
        p = radius.geometry(e["drawing"])
        sol = e["solution"]
        z = scores[k] = {"status": sol["status"], "valid": int(sol["status"] == "ok")}
        if initial:
            before = measure(p, m, gt, truth)
            check(before, initial["free" if k.startswith("late") else k])
            z["before"] = before
        if z["valid"]:
            q = radius.solver.restore(p, **sol["step"])
            z.update(
                local=radius.motion.peak(p, q), total=radius.motion.peak(anchor, q)
            )
            if z["local"] > 10.00001:
                raise ValueError("Local budget exceeded")
            if initial:
                z["after"] = measure(q, m, gt, truth)
    return {
        **{k: loc[k] for k in ("unseen", "novel", "key")},
        "eligible": int(bool(initial)),
        "scores": scores,
    }


def hit(x, h, phase="after"):
    v = x.get(phase)
    return int(
        bool(v) and not (v["cut"] or v["bad"]) and (not h or v["rms"] <= h + 1e-8)
    )


def groups(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    for group, n, count in (("all", 500, 301), ("unseen", 111, 29), ("novel", 42, 4)):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n or sum(r["eligible"] for r in seq) != count:
            raise ValueError("Changed groups")
        yield group, seq


def effects(seq, group, metric, fn):
    xs = np.array(
        [[fn(r["scores"][a]) - fn(r["scores"][b]) for a, b in PAIRS] for r in seq],
        dtype=float,
    )
    bounds = prior.interval(xs)
    orders = prior.cluster([r["key"] for r in seq], xs.tolist())
    for (a, b), (mean, lo, hi), o, vs in zip(PAIRS, bounds, orders, xs.T, strict=True):
        if mean != o["delta_ppm"]:
            raise ValueError("Mismatched estimates")
        yield {
            "group": group,
            "metric": metric,
            "arm": a,
            "control": b,
            "gain": int(sum(vs > 0)),
            "loss": int(sum(vs < 0)),
            "delta_ppm": int(mean),
            "lo": int(lo),
            "hi": int(hi),
            "orders": o["groups"],
            "cluster_lo": o["lo_ppm"],
            "cluster_hi": o["hi_ppm"],
        }


def decision(z):
    gain = z["predicted"] - z["equal"]
    return {
        "net": gain,
        "survives": int(gain >= 11 and z["predicted"] > z["shift"]),
        "early_net": z["predicted"] - z["late"],
        "late_net": z["late"] - z["late_equal"],
    }


def tables(rows):
    counts = []
    pairs = []
    motion = []
    for group, seq in groups(rows):
        for h in prior.LIMITS:
            pairs.extend(effects(seq, group, str(h or "all"), lambda z, h=h: hit(z, h)))
            pre = {}
            post = {}
            for k in src.ARMS:
                vs = [r["scores"][k] for r in seq]
                dif = [hit(z, h) - hit(z, h, "before") for z in vs]
                pre[k] = sum(hit(z, h, "before") for z in vs)
                post[k] = sum(hit(z, h) for z in vs)
                valid = [z for z in vs if z["valid"]]
                if h == 20:
                    motion.append(
                        {
                            "group": group,
                            "arm": k,
                            "n": len(seq),
                            "valid": len(valid),
                            "total_over10": sum(z["total"] > 10.00001 for z in valid),
                            **{
                                f + "_um": round(1000 * np.mean([z[f] for z in valid]))
                                if valid
                                else "na"
                                for f in ("local", "total")
                            },
                        }
                    )
                eligible = [z["after"] for z in vs if "after" in z]
                counts.append(
                    {
                        "group": group,
                        "mm": h or "all",
                        "arm": k,
                        "n": len(seq),
                        "eligible": sum(r["eligible"] for r in seq),
                        "eligible_solved": len(eligible),
                        "cut_ok": sum(not z["cut"] for z in eligible),
                        "length_ok": sum(not z["bad"] for z in eligible),
                        "located": sum(not h or z["rms"] <= h + 1e-8 for z in eligible),
                        "before": pre[k],
                        "after": post[k],
                        "fixed": dif.count(1),
                        "lost": dif.count(-1),
                    }
                )
            if group == "all" and h == 20:
                if list(pre.values()) != [60, 38, 37, 0, 0]:
                    raise ValueError("Changed control")
                gate = decision(post)
    return {
        "projected_screen_counts.csv": counts,
        "projected_screen_pairs.csv": pairs,
        "projected_screen_motion.csv": motion,
        "projected_screen_gate.csv": [gate],
    }


def archives(root, paired, refs):
    path = root / src.STUDY
    tag = old.read(path / "protocol.json")
    prior_tag = old.read(root / prior.STUDY / "protocol.json")
    if (
        tag["spec"] != old.digest(src.SPEC)
        or tag["code"] != old.digest(Path(src.__file__))
        or tag["archives"] != src.ARCHIVES
    ):
        raise ValueError("Changed projection")
    if prior_tag["refs"] != old.digest(refs) or prior_tag["paired"] != old.digest(
        paired / "paired.json"
    ):
        raise ValueError("Changed targets")
    return {
        src.STUDY: old.digest(path / "all/done.json"),
        **src.ARCHIVES,
        prior.STUDY: ORIGINAL,
    }


def run(root, paired, refs, published):
    old.private(root)
    parents = archives(root, paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in parents.items()]
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(src.SPEC),
        "archives": parents,
        "refs": old.digest(refs),
        "paired": old.digest(paired / "paired.json"),
        "modules": [
            old.digest(Path(m.__file__))
            for m in (src, prior, prior.rigid, base, radius, model)
        ],
        "helpers": model.signature(
            ("cluster_plan_rules", "summarize_visual_mates", "free_boundary_lengths")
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
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(p, f, i) for p, f in arc]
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
