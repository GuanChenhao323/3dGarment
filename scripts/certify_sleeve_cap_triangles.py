"""Independently reconstruct a three-source confusion graph using registered sleeve cap lengths."""

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from archived_sleeve_ratio import joins
from check_unilateral_source_collisions import replace_side, without_placements
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_complete_published_frozen import read as read_table
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

STATES = (1.04, 1.08, 1.16)


def run(a):
    p = read(a.frozen / "protocol.json")
    if p["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed source roster")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": p["source"],
            "states": list(STATES),
            "tolerance_mm": 3,
            "source": digest(Path(__file__)),
            "gate": "max_cap_error_mm",
        },
    )
    allrows = []
    for n, h, c, _ in roster(a):
        if a.only and a.only != f"{n}_{h}":
            continue
        dest = a.out / f"{n:02}_{h}.csv"
        if not dest.exists():
            f = a.dataset.joinpath(*c["gid"].split("__"))
            if digest(f / (f.name + "_design_params.yaml")) != c["design"]:
                raise ValueError("Different source pattern")
            cuts = {q: native_spec(c["gid"], f, q) for q in STATES}
            pats = {q: load_garmentcode(doc) for q, doc in cuts.items()}
            caps = {q: joins(pat)[1] for q, pat in pats.items()}
            for q in STATES:
                if caps[q] != caps[STATES[0]]:
                    raise ValueError(
                        "Mismatch between CAD scoring and native cap edges"
                    )
            rows = []
            for lo, hi in combinations(STATES, 2):
                delta = max(
                    abs(pats[lo].edge(s).length() - pats[hi].edge(s).length())
                    for s, t in caps[lo].values()
                )
                for fuller, other in (("left", "right"), ("right", "left")):
                    a_low = replace_side(cuts[lo], cuts[hi], fuller)
                    a_high = replace_side(cuts[hi], cuts[lo], other)
                    available = a_low is not None and a_high is not None
                    same = available and without_placements(
                        a_low
                    ) == without_placements(a_high)
                    rows.append(
                        {
                            "rank": n,
                            "enrollment": h,
                            "low_q": lo,
                            "high_q": hi,
                            "fuller_side": fuller,
                            "available": int(available),
                            "exact_flat": int(same),
                            "cap_target_gap_mm": delta,
                            "common_cap_lower_mm": delta / 2,
                            "edge_certified": int(same and delta / 2 > 3),
                        }
                    )
            with TemporaryDirectory(dir=a.out) as tmp:
                t = Path(tmp) / "case.csv"
                save(t, rows)
                t.replace(dest)
        allrows.extend(read_table(dest))
    if not a.only:
        with TemporaryDirectory(dir=a.out) as tmp:
            t = Path(tmp) / "all.csv"
            save(t, allrows)
            t.replace(a.out / "all.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "frozen", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--only")
    run(p.parse_args())
