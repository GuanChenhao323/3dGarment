"""Check fixed feasible scores while repeating the same local normalization step."""

import argparse
from base64 import b64decode
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT
from report_assignment_prior import save
from train_port_prices import (
    ORIGINAL,
    Decoder,
    Incidence,
    digest,
    pool,
    private,
    read,
    signature,
)

DRAW = "04a00218384aed046c05de488c2af0e36bf339bb79d8c1ed83ea831aacdd653f"
AUDIT = "bde5554fd671b8547ae0653d4012674f3e188053bc2537b9f8c2a57a14517b4d"
PLAN = Path("docs/port-price-invariance.md")
STEPS = (0, 1, 20)


@torch.no_grad()
def measure(dec, raw, sol):
    prices = Incidence(dec)
    group = torch.as_tensor(dec.groups, dtype=torch.long)
    parents = torch.arange(len(group))
    chosen = torch.as_tensor(sol, dtype=torch.long) + torch.as_tensor(dec.offsets[:-1])
    if not torch.equal(group[chosen], torch.arange(len(dec.keys)).expand_as(chosen)):
        raise ValueError("Group")
    indicator = torch.zeros_like(raw).scatter_(1, chosen, 1.0)
    lhs = dec.A @ indicator.numpy().T
    if np.any(lhs < dec.lo[:, None]) or np.any(lhs > dec.hi[:, None]):
        raise ValueError("Bad incumbent")
    inc = raw.gather(1, chosen).sum(1)
    z = raw
    recorded = [{} for _ in range(len(raw))]
    previous = None
    for j in range(max(STEPS) + 1):
        nxt, p, q, lam = prices.transfer(z, group, parents)
        drift = (z.gather(1, chosen).sum(1) - inc).abs()
        normal = pool(z, group, len(dec.keys)).sum(1) - inc
        if not torch.isfinite(normal).all() or drift.max() > 1e-7:
            raise ValueError("Score drift")
        if previous is not None and (normal > previous + 1e-7).any():
            raise ValueError("Dual bound")
        d = prices.degree[:, None]
        previous = normal + (
            (torch.expm1(-lam * d) * p + torch.expm1(lam * d) * q) / d
        ).sum(0)
        if (previous > normal + 1e-7).any():
            raise ValueError("Positive upper bound")
        if j in STEPS:
            peak = torch.full_like(chosen, -torch.inf, dtype=z.dtype).scatter_reduce_(
                1, group.expand_as(z), z, "amax"
            )
            idx = parents.expand_as(z)
            best = torch.full_like(chosen, len(group)).scatter_reduce_(
                1,
                group.expand_as(z),
                torch.where(z == peak[:, group], idx, len(group)),
                "amin",
            )
            gap = peak.sum(1) - inc
            if (gap < -1e-7).any():
                raise ValueError("Invalid upper bound")
            hard = np.abs(
                dec.A[dec.start :]
                @ torch.zeros_like(raw).scatter_(1, best, 1.0).numpy().T
            ).sum(0)
            soft = (p - q).abs()
            for i, row in enumerate(recorded):
                row[str(j)] = {
                    "hard": int(hard[i]),
                    "consistent": int(not hard[i]),
                    "l1_micro": round(float(soft[:, i].sum()) * 1e6),
                    "peak_micro": round(float(soft[:, i].max()) * 1e6),
                    "gap_micro": round(float(gap[i]) * 1e6),
                    "normal_micro": round(float(normal[i]) * 1e6),
                    "drift_pico": round(float(drift[i]) * 1e12),
                }
        z = nxt
    return recorded


def totals(rows):
    table = []
    for k, n in SUPPORT.items():
        g = [r for r in rows if k == "all" or r[k]]
        if len(g) != n:
            raise ValueError("Population")
        for arm in rows[0]["methods"]:
            initial = [r["methods"][arm]["0"] for r in g]
            for j in STEPS:
                v = [r["methods"][arm][str(j)] for r in g]
                table.append(
                    {
                        "subset": k,
                        "n": n,
                        "arm": arm,
                        "step": j,
                        **{
                            f: (max if f in ("peak_micro", "drift_pico") else sum)(
                                x[f] for x in v
                            )
                            for f in v[0]
                        },
                        "fewer": sum(
                            x["hard"] < y["hard"]
                            for x, y in zip(v, initial, strict=True)
                        ),
                        "more": sum(
                            x["hard"] > y["hard"]
                            for x, y in zip(v, initial, strict=True)
                        ),
                    }
                )
    return {"price_invariance.csv": table}


def run(root, first, published):
    private(root)
    torch.set_num_threads(1)
    src = root / "port_price_draw"
    audit = root / "port_price_audit"
    fit = root / "typed_fit/all/done.json"
    _, fi = inputs(src, "all", "plan_port_prices")
    _, gi = inputs(audit, "all", "audit_port_prices")
    if (
        digest(src / "all/done.json"),
        digest(audit / "all/done.json"),
        digest(fit),
    ) != (DRAW, AUDIT, ORIGINAL):
        raise ValueError("Sources")
    out = root / "port_price_invariance"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": signature(
            (
                "train_port_prices",
                "train_typed_links",
                "plan_port_prices",
                "audit_port_prices",
                "decode_boundary_bundles",
                "report_assignment_prior",
            )
        ),
        "plan": digest(PLAN),
        "draw": DRAW,
        "audit": AUDIT,
    }
    if not published:
        model = read(fit)
        dec = Decoder(list(map(tuple, model["keys"])), model["vocab"])
        rows = []
        seq = list(PILOT if first else range(1, 501))
        for offset in range(0, len(seq), 32):
            keys = seq[offset : offset + 32]
            data = [checked(src, fi, i) for i in keys]
            results = {}
            for arm in data[0]["plans"]:
                z = np.array(
                    [
                        np.frombuffer(
                            b64decode(p["local"][arm]["logits"], validate=True),
                            dtype="<f4",
                        )
                        for p in data
                    ],
                    dtype=float,
                )
                sol = [p["plans"][arm]["picks"] for p in data]
                results[arm] = measure(dec, torch.from_numpy(z), sol)
            for t, i in enumerate(keys):
                a = checked(audit, gi, i)
                methods = {k: v[t] for k, v in results.items()}
                for k, r in a["audit"].items():
                    b = methods[k]["0"]
                    if (
                        b["hard"] != r["endpoints_extra"] + r["endpoints_missing"]
                        or abs(b["l1_micro"] - r["soft_l1_micro"]) > 1
                        or abs(b["gap_micro"] - r["regret_micro"]) > 1
                    ):
                        raise ValueError("Changed local winners")
                rows.append(
                    {
                        "rank": i,
                        "input": fi[f"case_{i:03d}.json"],
                        "novel": a["novel"],
                        "unseen": a["unseen"],
                        "methods": methods,
                    }
                )
        seal(out, stamp, rows, first)
    part = "first" if first else "all"
    print(digest(out / part / "done.json"))
    if first:
        return
    m, idx = inputs(out, part, Path(__file__).stem)
    if m != stamp:
        raise ValueError("Protocol")
    save(out / "all", totals([checked(out, idx, i) for i in range(1, 501)]), published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("first", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
