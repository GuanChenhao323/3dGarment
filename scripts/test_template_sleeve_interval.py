"""Can a shared drafting template predict the correct interval of received seam measurements?"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.core.sleeve_record import unpack_sleeves


def limits(q, bounds):
    center = np.asarray(q)
    step = (np.asarray(bounds)[:, 1] - 1) / 127
    ticks = np.rint((center - 1) / step).astype(int)
    low = np.where(ticks == 1, np.nextafter(1.0, 2.0), center - 0.5 * step)
    high = np.minimum(np.asarray(bounds)[:, 1], center + 0.5 * step)
    return low, high


def assess(a, item, rank):
    bounds, _, packet = author_record(a.data, item)
    q = unpack_sleeves(packet, bounds)
    src = prepare_actions(a.data, item)
    low, high = limits(q, bounds)
    # Four corners also exercise possible dependence on the opposite sleeve.
    grid = [
        q,
        (low[0], low[1]),
        (low[0], high[1]),
        (high[0], low[1]),
        (high[0], high[1]),
    ]
    samples = []
    for values in grid:
        draft = src.draft(tuple(float(v) for v in values))
        if draft is not None:
            samples.append(observed(draft, fine=True)[0])
    complete = len(samples) == len(grid)
    if complete:
        lower = np.min(samples, axis=0)
        upper = np.max(samples, axis=0)
    raw = [side_bytes(src.source, s) for s in SIDES]
    stamp = bytes([16 * tag(raw[0]) + tag(raw[1])])
    receipts = {"intact": src.declared}
    for i, side in enumerate(SIDES):
        lo, hi = bounds[i]
        near = max(
            lo,
            min(
                hi,
                q[i] + (0.45 if src.declared[i] <= q[i] else -0.45) * ((hi - lo) / 127),
            ),
        )
        for name, v in (("erased", 1.0), ("positive", 1.5), ("within_bin", near)):
            incoming = list(src.declared)
            incoming[i] = v
            receipts[side + "_" + name] = tuple(incoming)
    rows = []
    for arm, incoming in receipts.items():
        act = prepare_actions(a.data, item, incoming)
        received = [side_bytes(act.incoming, s) for s in SIDES]
        unchanged = [u == v for u, v in zip(received, raw, strict=True)]
        measured, _ = observed(act.incoming, fine=True)
        compatible = [
            complete and lower[i] - 1e-12 <= v <= upper[i] + 1e-12
            for i, v in enumerate(measured)
        ]
        tags = [
            tag(s) == v for s, v in zip(received, divmod(stamp[0], 16), strict=True)
        ]
        base = act.candidate(q)
        for method, keep in (
            ("template_interval", compatible),
            (
                "tag_template_interval",
                [t and k for t, k in zip(tags, compatible, strict=True)],
            ),
        ):
            fixed = deepcopy(base)
            if all(keep):
                fixed = act.incoming
            elif fixed is not None:
                for i, s in enumerate(SIDES):
                    if keep[i]:
                        for h in ("f", "b"):
                            k = f"{s}_sleeve_{h}"
                            fixed["pattern"]["panels"][k] = deepcopy(
                                act.incoming["pattern"]["panels"][k]
                            )
            edited = (
                relative(fixed, act.draft(q), act.draft(act.future(q)))
                if fixed is not None
                else None
            )
            rp, ep = metric(fixed, act.source), metric(edited, act.target)
            saved = sum(
                unchanged[i] and fixed is not None and side_bytes(fixed, s) == raw[i]
                for i, s in enumerate(SIDES)
            )
            rows.append(
                {
                    "rank": rank,
                    "method": method,
                    "arm": arm,
                    "bytes": 2 + int(method.startswith("tag")),
                    "complete_grid": int(complete),
                    "intact_sides": sum(unchanged),
                    "intact_preserved": saved,
                    "changed_copied": sum(
                        k and not u for k, u in zip(keep, unchanged, strict=True)
                    ),
                    "joint": int(rp["full"] and ep["full"]),
                    "repair_mm": rp["sleeve_mm"],
                    "edit_mm": ep["sleeve_mm"],
                    "edit_cap_mm": ep["cap_mm"],
                }
            )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort["positions"] not in ([1729, 1878], [1345, 1728]):
        raise ValueError("Unexpected cohort")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "source": digest(Path(__file__)),
            "grid": "four bounds and center",
        },
    )
    rows = []
    for n, item in enumerate(cohort["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            atomic_table(dest, assess(a, item, n))
        rows.extend(table(dest))
    if rows:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
