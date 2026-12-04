"""Compare keeping an authored asymmetry with two symmetric histories on the same received cut."""

import argparse
import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from archived_sleeve_ratio import joins
from audit_sleeve_floor_information import ordered
from check_unilateral_source_collisions import replace_side, without_placements
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from repair_mirrored_sleeve_sides import mirror
from semantic_sleeve_edit import emphasize
from summarize_complete_published_frozen import read as csvrows
from test_one_sided_sleeve_intent import side_evidence
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

STATES = ("both_plain", "both_gather", "one_gather")
HIGH = 1.16
LATER = min(HIGH + 0.05, 1.20)


def native(gid, folder, base, left, right):
    d = deepcopy(base)
    for k in d["left"].keys() & d.keys():
        d["left"][k] = deepcopy(d[k])
    d["left"]["enable_asym"]["v"] = True
    for part, value in ((d["left"], left), (d, right)):
        p = part["sleeve"]["connect_ruffle"]
        if not p["range"][0] <= value <= p["range"][1]:
            raise ValueError("Source value outside program range")
        p["v"] = value
    return draft_design(gid, folder, d)


def plan(bits):
    return ("both_plain", "one_gather", "both_gather")[sum(bits)]


def edit(fixed, action, fuller, arm, folder):
    if action == "both_plain" or fixed is None:
        return fixed
    proxy = mirror(fixed, fuller) if action == "one_gather" else fixed
    if proxy is None:
        return None
    raw, out = folder / "proxy.json", folder / "edited.json"
    raw.write_text(json.dumps(proxy))
    emphasize(raw, arm, out, True)
    changed = read(out)
    out.unlink()
    return replace_side(fixed, changed, fuller) if action == "one_gather" else changed


def evaluate(gid, folder, base, arm, tmp):
    symmetric = {q: native(gid, folder, base, q, q) for q in (1.0, HIGH, LATER)}
    for side, other in (("left", "right"), ("right", "left")):

        def asym(q, side=side):
            return native(
                gid,
                folder,
                base,
                q if side == "left" else 1.0,
                q if side == "right" else 1.0,
            )

        original = dict(
            zip(STATES, (symmetric[1.0], symmetric[HIGH], asym(HIGH)), strict=True)
        )
        future = dict(
            zip(STATES, (symmetric[1.0], symmetric[LATER], asym(LATER)), strict=True)
        )
        receipts = [
            replace_side(symmetric[1.0], symmetric[HIGH], side),
            replace_side(symmetric[HIGH], symmetric[1.0], other),
            original["one_gather"],
        ]
        available = all(x is not None for x in receipts)
        if available:
            flat = [without_placements(x) for x in receipts]
            equal = flat[0] == flat[1] == flat[2]
            same_cad = (
                ordered(receipts[0]) == ordered(receipts[1]) == ordered(receipts[2])
            )
        else:
            flat = [None] * 3
            equal = same_cad = False
        pats = {k: load_garmentcode(v) for k, v in original.items()}
        caps = [joins(pats[k])[1] for k in STATES]
        if not caps[0] == caps[1] == caps[2]:
            raise ValueError("Different sleeve-cap correspondences")
        bounds = {
            a + "_" + b + "_mm": max(
                abs(pats[a].edge(s).length() - pats[b].edge(s).length())
                for s, t in caps[0].values()
            )
            / 2
            for a, b in combinations(STATES, 2)
        }
        cache = {}
        for i, history in enumerate(STATES):
            obs = flat[0] if equal else flat[i]
            src_flags = side_evidence(original[history])[0]
            policies = {
                **{x: x for x in STATES},
                "overall_class": "both_plain"
                if history == "both_plain"
                else "both_gather",
                "declared_sides": history,
                "source_ruler_sides": plan(list(src_flags.values())),
            }
            for method, action in policies.items():
                key = (0 if equal else i, action)
                if key not in cache:
                    fixed = edited = None
                    if available:
                        q = side_evidence(obs)[1]
                        high = max(q, key=q.get)
                        low = min(q, key=q.get)
                        if high == low:
                            raise ValueError(
                                "Equal received ratios on a registered mixed cut"
                            )
                        fixed = (
                            obs
                            if action == "one_gather"
                            else mirror(obs, low if action == "both_plain" else high)
                        )
                        edited = edit(fixed, action, high, arm, tmp)
                    cache[key] = (fixed, edited)
                fixed, edited = cache[key]
                a, b = (
                    score(fixed, pats[history]),
                    score(edited, load_garmentcode(future[history])),
                )
                yield dict(
                    fuller_side=side,
                    history=history,
                    method=method,
                    action=action,
                    available=int(available),
                    same_flat=int(equal),
                    same_full_cad=int(same_cad),
                    **bounds,
                    cap_certificate=int(equal and min(bounds.values()) > 3),
                    repair=a["full"],
                    edit=b["full"],
                    joint=a["full"] * b["full"],
                    repair_cap_mm=a["cap_mm"],
                    edit_cap_mm=b["cap_mm"],
                    repair_sleeve_mm=a["sleeve_mm"],
                    edit_sleeve_mm=b["sleeve_mm"],
                )


def run(a):
    reg = read(a.frozen / "protocol.json")
    if reg["source"] != digest(a.study / "registration.json"):
        raise ValueError("Source roster changed")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": reg["source"],
            "script": digest(Path(__file__)),
            "native": digest(
                Path(__file__).with_name("estimate_cap_fullness_from_surface.py")
            ),
            "fuller": HIGH,
            "next_fuller": LATER,
            "states": list(STATES),
        },
    )
    out = []
    for n, h, c, _ in roster(a):
        if a.only and a.only != f"{n}_{h}":
            continue
        dest = a.out / f"{n:02}_{h}.csv"
        if not dest.exists():
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            cfg = folder / (folder.name + "_design_params.yaml")
            if digest(cfg) != c["design"]:
                raise ValueError("Source design changed")
            d = load_yaml(cfg)["design"]
            arm = (
                10
                * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                    "arm_length"
                ]
            )
            with TemporaryDirectory(dir=a.out) as tmp:
                work = Path(tmp)
                t = work / "case.csv"
                save(
                    t,
                    [
                        dict(rank=n, enrollment=h, **r)
                        for r in evaluate(c["gid"], folder, d, arm, work)
                    ],
                )
                t.replace(dest)
        out.extend(csvrows(dest))
    if not a.only:
        with TemporaryDirectory(dir=a.out) as tmp:
            t = Path(tmp) / "all.csv"
            save(t, out)
            t.replace(a.out / "all.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "frozen", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--only")
    run(p.parse_args())
