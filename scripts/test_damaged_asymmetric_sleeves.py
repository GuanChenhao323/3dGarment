"""Restore left and right declared sleeve settings after at most one native substitution."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from archived_sleeve_ratio import joins
from audit_sleeve_floor_information import ordered
from check_unilateral_source_collisions import replace_side, without_placements
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from repair_mirrored_sleeve_sides import mirror
from summarize_complete_published_frozen import read as csvrows
from test_authored_asymmetric_sleeves import HIGH, LATER, edit, native, plan
from test_one_sided_sleeve_intent import side_evidence
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

SIDES = ("left", "right")
STATES = tuple(product((0, 1), repeat=2))


def name(flags):
    return "".join(str(int(v)) for v in flags)


def classify(doc):
    ratios = side_evidence(doc)[1]
    return tuple(int(ratios[s] > (1 + HIGH) / 2) for s in SIDES)


def one_side(doc, side, desired, arm, root):
    proxy = mirror(doc, side)
    if proxy is None:
        return None
    with TemporaryDirectory(dir=root) as td:
        raw, out = Path(td) / "in.json", Path(td) / "out.json"
        raw.write_text(json.dumps(proxy))
        edit_file(
            raw, out, arm, HIGH if desired else 1.0, absolute=True, program_bounds=True
        )
        return read(out)


def restore(obs, received, desired, mode, template, arm, root):
    fixed = obs
    for i, side in enumerate(SIDES):
        if received[i] == desired[i]:
            continue
        if mode == "template":
            candidate = template()
        elif received[1 - i] == desired[i]:
            candidate = mirror(obs, SIDES[1 - i])
        elif mode == "local":
            candidate = one_side(obs, side, desired[i], arm, root)
        else:
            continue
        if candidate is None:
            return None
        fixed = replace_side(fixed, candidate, side)
        if fixed is None:
            return None
    return fixed


def policies(obs, src, ruler):
    yield "receipt", obs, "mirror"
    for preferred in (0, 1):
        counted = (
            src
            if src[0] == src[1]
            else obs
            if obs[0] != obs[1]
            else tuple(int(i == preferred) for i in range(2))
        )
        yield "count_" + SIDES[preferred], counted, "local"
    yield "declared_mirror", src, "mirror"
    yield "declared_local", src, "local"
    yield "measured_local", ruler, "local"
    yield "declared_template", src, "template"


def histories(gid, folder, base, arm, root):
    def draft(flags, high):
        return native(gid, folder, base, *(high if bit else 1.0 for bit in flags))

    original = {k: draft(k, HIGH) for k in STATES}
    future = {
        k: load_garmentcode(draft(k, LATER))
        if any(k)
        else load_garmentcode(original[k])
        for k in STATES
    }
    pats = {k: load_garmentcode(d) for k, d in original.items()}
    rulers = {k: classify(d) for k, d in original.items()}
    caps = joins(pats[(0, 0)])[1]
    if any(joins(p)[1] != caps for p in pats.values()):
        raise ValueError("Inconsistent native cap correspondence")
    for observed in STATES:
        pool = [
            observed,
            (1 - observed[0], observed[1]),
            (observed[0], 1 - observed[1]),
        ]
        cuts = [
            original[observed],
            replace_side(original[pool[1]], original[observed], "left"),
            replace_side(original[pool[2]], original[observed], "right"),
        ]
        available = all(x is not None for x in cuts)
        flat = [without_placements(d) if d is not None else None for d in cuts]
        same_flat = available and flat[0] == flat[1] == flat[2]
        same_cad = available and ordered(cuts[0]) == ordered(cuts[1]) == ordered(
            cuts[2]
        )
        separation = min(
            max(
                abs(pats[k].edge(s).length() - pats[j].edge(s).length())
                for s, t in caps.values()
            )
            / 2
            for k, j in combinations(pool, 2)
        )
        memo = {}
        for i, src in enumerate(pool):
            obs = flat[0] if same_flat else flat[i]
            flags = classify(obs) if obs is not None else (0, 0)
            for m, desired, mode in policies(flags, src, rulers[src]):
                key = (0 if same_flat else i, desired, mode)
                if key not in memo:
                    fixed = edited = None
                    if obs is not None:
                        fixed = restore(
                            obs,
                            flags,
                            desired,
                            mode,
                            lambda desired=desired: original[desired],
                            arm,
                            root,
                        )
                        fuller = "left" if desired[0] else "right"
                        edited = edit(fixed, plan(desired), fuller, arm, root)
                    memo[key] = fixed, edited
                fixed, edited = memo[key]
                a, b = score(fixed, pats[src]), score(edited, future[src])
                yield {
                    "received": name(observed),
                    "source": name(src),
                    "damage": ("intact", "left", "right")[i],
                    "method": m,
                    "measured_input": name(flags) if obs is not None else "",
                    "selected": name(desired),
                    "available": int(obs is not None),
                    "same_full_cad": int(same_cad),
                    "same_flat": int(same_flat),
                    "common_cap_lower_mm": separation,
                    "cap_certificate": int(same_flat and separation > 3),
                    "repair": a["full"],
                    "edit": b["full"],
                    "joint": a["full"] * b["full"],
                    "repair_sleeve_mm": a["sleeve_mm"],
                    "repair_other_mm": a["other_mm"],
                    "repair_cap_mm": a["cap_mm"],
                    "edit_sleeve_mm": b["sleeve_mm"],
                    "edit_cap_mm": b["cap_mm"],
                }


def run(a):
    protocol = read(a.frozen / "protocol.json")
    if protocol["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed design roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": protocol["source"],
            "script": digest(Path(__file__)),
            "native": digest(
                Path(__file__).with_name("test_authored_asymmetric_sleeves.py")
            ),
            "fullness": HIGH,
            "next_fullness": LATER,
        },
    )
    rows = []
    for n, h, c, _ in roster(a):
        if a.only and a.only != f"{n}_{h}":
            continue
        dst = a.out / f"{n:02}_{h}.csv"
        if not dst.exists():
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            cfg = folder / (folder.name + "_design_params.yaml")
            if digest(cfg) != c["design"]:
                raise ValueError("Changed native design")
            base = load_yaml(cfg)["design"]
            arm = (
                10
                * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                    "arm_length"
                ]
            )
            with TemporaryDirectory(dir=a.out) as td:
                work = Path(td)
                t = work / "case.csv"
                save(
                    t,
                    [
                        dict(rank=n, enrollment=h, **r)
                        for r in histories(c["gid"], folder, base, arm, work)
                    ],
                )
                t.replace(dst)
        rows.extend(csvrows(dst))
    if not a.only:
        with TemporaryDirectory(dir=a.out) as td:
            t = Path(td) / "all.csv"
            save(t, rows)
            t.replace(a.out / "all.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--only")
    run(p.parse_args())
