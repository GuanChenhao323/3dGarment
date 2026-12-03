"""Drape the decoded midpoint, including its actual error, on the analytic seam family."""

import argparse
import math
from pathlib import Path

import numpy as np
from archived_sleeve_ratio import bounds, decode
from drape_printed_sleeve_pilot import sample
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_printed_sleeve_pilot import quality, score
from test_curved_sleeve_basting import assemble
from test_shared_sleeve_reach_families import save

from sewable.pipeline.xpbd import XPBDConfig, simulate


def lengths(source, incoming):
    # The one-seam analogue of the symmetric four-join receiver. Repeating the
    # same constraint changes neither the feasible interval nor the decision.
    code = 0 if source == 200 else 7
    q = decode(bounds(3), code, [(incoming, 200)] * 4)
    base = incoming if q is None else 200 * q
    return round(base, 6), round(1.1 * base, 6)


def run(a):
    reference = digest(a.prior / "protocol.json")
    base = read(a.prior / "protocol.json")
    if (
        base["method"] != "aligned3"
        or base["spacing"] != 8
        or base["config"] != digest(a.config)
        or base["assembly"]
        != digest(Path(__file__).with_name("test_curved_sleeve_basting.py"))
    ):
        raise ValueError("Wrong reference")
    if len(list(score(a.prior))) != 16:
        raise ValueError("Missing qualified-reference study")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "reference": reference,
            "config": base["config"],
            "code": digest(Path(__file__)),
            "receiver": digest(Path(__file__).with_name("archived_sleeve_ratio.py")),
        },
    )
    sig = digest(a.out / "protocol.json")
    cfg = XPBDConfig.from_yaml(
        str(a.config), fabric="cotton", backend="warp", device="cpu", record_every=10000
    )
    drapes = {}
    for seed in (0, 1):
        for l in (200, 220, 240, 264):
            ref = read(a.prior / f"cap{l}_start{seed}.json")
            if ref["protocol"] != reference or not quality(ref):
                raise ValueError("Invalid independent reference")
            drapes[l, seed] = ref
        for l in sorted(
            {
                x
                for source, incoming in ((200, 240), (240, 200))
                for x in lengths(source, incoming)
            }
        ):
            dest = a.out / f"cap{l:g}_start{seed}.json"
            if not dest.exists():
                mesh, pins, hem = sample(l, seed, 8)
                fixed = mesh.x[pins].copy()
                assemble(mesh, l, "aligned3")
                res = simulate(mesh, None, cfg, pinned=pins.tolist())
                if (
                    not np.isfinite(res.final).all()
                    or np.max(abs(res.final[pins] - fixed)) > 0.01
                ):
                    raise ValueError("Support or solver failure")
                delta = res.final[hem] - res.final[pins[1]]
                record_json(
                    dest,
                    {
                        "protocol": sig,
                        "length": l,
                        "seed": seed,
                        "drop_mm": float(-delta[1]),
                        "depth_mm": float(delta[2]),
                        "summary": res.summary(),
                    },
                )
            d = read(dest)
            if (d["protocol"], d["length"], d["seed"]) != (sig, l, seed):
                raise ValueError("Wrong cached drape")
            drapes[l, seed] = d
    rows = []
    for seed in (0, 1):
        for source in (200, 240):
            other = 440 - source
            for incoming in (200, 240):
                for mode, values in (
                    ("matched", lengths(source, incoming)),
                    ("swapped", lengths(other, incoming)),
                    ("keep", (incoming, round(incoming * 1.1))),
                    ("supplied", (source, round(source * 1.1))),
                ):
                    for phase, l, expected, alt in zip(
                        ("repair", "edit"),
                        values,
                        (source, round(source * 1.1)),
                        (other, round(other * 1.1)),
                        strict=True,
                    ):
                        d = drapes[l, seed]
                        r = drapes[expected, 1 - seed]
                        wrong = drapes[alt, 1 - seed]

                        def dist(z, d=d):
                            return math.hypot(
                                z["drop_mm"] - d["drop_mm"],
                                z["depth_mm"] - d["depth_mm"],
                            )

                        err = dist(r)
                        valid = quality(d) * quality(r) * quality(wrong)
                        rows.append(
                            {
                                "source": source,
                                "receipt": incoming,
                                "seed": seed,
                                "phase": phase,
                                "method": mode,
                                "cut_mm": l,
                                "cap_error_mm": abs(l - expected),
                                "drop_mm": d["drop_mm"],
                                "depth_mm": d["depth_mm"],
                                "hem_error_mm": err,
                                "alternate_error_mm": dist(wrong),
                                "usable": valid,
                                "crossings": d["summary"]["penetration"][
                                    "self_intersecting_edges"
                                ],
                                "gap_mm": d["summary"]["seam_alignment_max_mm"],
                                "static_frame": d["summary"]["static_frame"],
                                "correct": int(valid and err < dist(wrong)),
                                "within_3mm": int(
                                    valid and err <= 3 and abs(l - expected) <= 3
                                ),
                            }
                        )
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "prior", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
