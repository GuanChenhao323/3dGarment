"""Use the received, pre-drape sleeve placements as measurements of the hidden source program."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from archived_sleeve_ratio import joins
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from sleeve_source_seam_measurements import calibrated_class
from stress_sleeve_placement import CHALLENGES
from stress_sleeve_placement import METHODS as STRESS_METHODS
from stress_sleeve_placement import evaluate as stress
from summarize_complete_published_frozen import read as csvrows
from test_one_sided_sleeve_intent import combine, side_evidence
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode


def placements(doc):
    pat = load_garmentcode(doc)
    _, pairs = joins(pat)

    def translation(pair):
        sleeve, torso = pair
        return np.subtract(
            pat.panels[sleeve[0]].placement["translation"],
            pat.panels[torso[0]].placement["translation"],
        )

    return np.stack([translation(pair) for _, pair in sorted(pairs.items())])


def run(a):
    reg = read(a.frozen / "protocol.json")
    if reg["source"] != digest(a.study / "registration.json"):
        raise ValueError("Different test roster")
    receipts = {
        (r["rank"], r["history"]): r
        for r in reg["cases"].values()
        if r["condition"] == "substituted"
    }
    bank = {
        (int(r["rank"]), r["history"], r["damage"], r["method"]): r
        for r in csvrows(a.prior)
    }
    original = {}
    if a.stress_reference:
        original = {
            (int(r["rank"]), r["history"], r["damage"]): r
            for r in csvrows(a.stress_reference)
            if r["method"] == "placement"
        }
    grid = [1 + i / 100 for i in range(21)]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": reg["source"],
            "frozen": digest(a.frozen / "protocol.json"),
            "prior": digest(a.prior),
            "source": digest(Path(__file__)),
            "grid": grid,
            **(
                {
                    "stress_reference": digest(a.stress_reference),
                    "stress_code": digest(
                        Path(__file__).with_name("stress_sleeve_placement.py")
                    ),
                }
                if a.stress_reference
                else {}
            ),
        },
    )
    rows = []
    for n, h, c, _ in roster(a):
        dest = a.out / f"{n:02}_{h}.csv"
        if not dest.exists():
            f = a.dataset.joinpath(*c["gid"].split("__"))
            src = f / (f.name + "_specification.json")
            info = receipts[n, h]
            rp = Path(info["receipt"])
            if (
                digest(src) != c["spec"]
                or digest(rp) != info["paper_digest"]
                or digest(f / (f.name + "_design_params.yaml")) != c["design"]
            ):
                raise ValueError("Changed source, program or receipt")
            source = read(src)
            loc = relative(source, native_spec(c["gid"], f, None), read(rp))
            # Both candidates are drafted from the same known template, always overriding the source fullness.
            refs = np.stack([placements(native_spec(c["gid"], f, q)) for q in grid])
            rec = []
            for side, inc in (
                ("left", combine(loc, source)),
                ("right", combine(source, loc)),
            ):
                if a.stress_reference:
                    baseline = original[n, h, side]
                    if int(baseline["available"]) != int(inc is not None):
                        raise ValueError("Different stress cohort")
                    if inc is None:
                        sr = [
                            {
                                "challenge": v,
                                "method": m,
                                "available": 0,
                                "selected": None,
                                "ask": 0,
                                "repair": 0,
                                "edit": 0,
                                "joint": 0,
                            }
                            for v in CHALLENGES
                            for m in STRESS_METHODS
                        ]
                    else:
                        labels, _, geometric = side_evidence(inc)
                        actions = {
                            labels[s]: bank[n, h, side, "trust_" + s]
                            for s in ("left", "right")
                        }
                        if set(actions) != {True, False} or any(
                            int(row["selected"]) != k for k, row in actions.items()
                        ):
                            raise ValueError(
                                "Stress test requires both executed actions"
                            )
                        sr = stress(
                            placements(inc),
                            refs,
                            baseline,
                            actions,
                            geometric,
                            calibrated_class(load_garmentcode(source), 0.1),
                        )
                    rec.extend(dict(rank=n, history=h, damage=side, **r) for r in sr)
                    continue
                if inc is not None:
                    observed = placements(inc)
                    dist = np.sqrt(
                        np.mean(np.sum((refs - observed) ** 2, axis=2), axis=1)
                    )
                    i = int(np.argmin(dist))
                    labels, qs, geometric = side_evidence(inc)
                    if labels["left"] == labels["right"]:
                        raise ValueError(
                            "Need both pre-executed geometric decisions to compare placements"
                        )

                    vals = {
                        "fitted_q": grid[i],
                        "plain_mm": dist[0],
                        "gather_mm": float(min(dist[1:])),
                        "residual_mm": dist[i],
                    }
                    choices = {"placement": bool(i), "paper": geometric}
                    for method, flag in choices.items():
                        s = "left" if labels["left"] == flag else "right"
                        row = bank[n, h, side, "trust_" + s]
                        if (
                            row["selected"] != str(int(flag))
                            or abs(float(row["target_q"]) - (qs[s] if flag else 1.0))
                            > 1e-8
                        ):
                            raise ValueError(
                                "Action table differs from the measured input"
                            )
                        if method == "paper":
                            original = bank[n, h, side, "received_ruler"]
                            if any(
                                row[k] != original[k]
                                for k in ("selected", "repair", "edit", "joint")
                            ):
                                raise ValueError(
                                    "Fallback differs from original baseline"
                                )
                        rec.append(
                            dict(
                                rank=n,
                                history=h,
                                damage=side,
                                method=method,
                                available=1,
                                selected=int(flag),
                                correct=int(flag == (h == "gather")),
                                repair=row["repair"],
                                edit=row["edit"],
                                joint=row["joint"],
                                **vals,
                            )
                        )
                else:
                    for method in ("placement", "paper"):
                        rec.append(
                            {
                                "rank": n,
                                "history": h,
                                "damage": side,
                                "method": method,
                                "available": 0,
                                "selected": None,
                                "correct": 0,
                                "repair": 0,
                                "edit": 0,
                                "joint": 0,
                            }
                        )
            with TemporaryDirectory(dir=a.out) as td:
                t = Path(td) / "results.csv"
                save(t, rec)
                t.replace(dest)
        rows.extend(csvrows(dest))
    if not (a.out / "all.csv").exists():
        save(a.out / "all.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "frozen", "prior", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--stress-reference", type=Path)
    run(p.parse_args())
