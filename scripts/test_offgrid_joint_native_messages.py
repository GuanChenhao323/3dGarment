"""Challenge a fixed joint response dictionary at the unseen midpoints of its source grid."""

import argparse
import json
import os
import subprocess
import sys
from functools import cache
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from bound_joint_native_messages import signature, wide
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_unilateral_edit, unpack_unilateral_edit


def verify(a):
    import scipy

    if scipy.__version__ != "1.14.1":
        raise ValueError("Wrong observation edition")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    obs = None
    for v in read(a.values):
        doc = draft_design(a.gid, a.folder, settings(cfg, "both", v))
        raw = canonical(observed_doc(doc, True))
        if obs is not None and obs != raw:
            raise ValueError("Off-grid reception differs from the registered receipt")
        obs = raw


def run(a):
    plan = a.cohort / "protocol.json"
    prev = read(a.library / "protocol.json")
    if prev["cohort"] != digest(plan):
        raise ValueError("Different cohort")
    rank = prev["rank"]
    item = read(plan)["roster"][rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    public = folder / (folder.name + "_design_params.yaml")
    if digest(public) != item["design"]:
        raise ValueError("Changed public program")
    bounds = load_yaml(public)["design"]["left"]["sleeve"]["length"]["range"]
    training = table(a.library / "scores.csv")
    if len(training) != 68 or any(z["joint"] != "1" for z in training):
        raise ValueError("Incomplete source dictionary")
    grid = sorted({float(z["length"]) for z in training})
    lookup = {
        (int(z["source_edition"]), z["side"], int(z["index"])): int(z["label"])
        for z in training
    }
    rep = {
        int(z["label"]): (
            int(z["representative_edition"]),
            z["representative_side"],
            float(z["representative_length"]),
        )
        for z in training
    }
    if len(grid) != 17 or len(rep) != int(training[0]["upper_symbols"]):
        raise ValueError("Incomplete public alphabet")
    mid = [(a + b) / 2 for a, b in pairwise(grid)]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "library": digest(a.library / "scores.csv"),
            "rank": rank,
            "challenge": "16 interstitial lengths; exact common 1.14.1 both-gather receipt verified for each; source side and edition unrestricted",
            "controls": "nearest grid source by index (lower grid point at the midpoint), any valid response in the frozen dictionary from an encoder that checks native targets, fixed packed uniform byte",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    env = os.environ.copy()
    older = {**env, "PYTHONPATH": str(a.overlay) + os.pathsep + env["PYTHONPATH"]}
    libs = []
    with TemporaryDirectory(dir=a.out) as tmpdir:
        tmp = Path(tmpdir)
        inp, out = tmp / "values.json", tmp / "actions.json"
        inp.write_text(json.dumps([grid[0], *mid, grid[-1]]))
        subprocess.run(
            [sys.executable, __file__, "verify", gid, folder, inp],
            env=older,
            check=True,
        )
        for v in (0, 1):
            ticks = {
                unpack_unilateral_edit(
                    pack_unilateral_edit("left", v, z, bounds), bounds
                )[2]
                for z in mid
            }
            values = set(mid) | ticks | {n for ed, _, n in rep.values() if ed == v}
            inp.write_text(json.dumps(sorted(values)))
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("test_joint_native_handoff.py"),
                    "actions",
                    gid,
                    folder,
                    str(v),
                    inp,
                    out,
                ],
                env=older if v else env,
                check=True,
            )
            libs.append(read(out))

    def cuts(key):
        ed, side, value = key
        lib = libs[ed][str(value)]
        return lib[side], lib["edit_" + side]

    @cache
    def sig(key):
        return tuple(signature(doc) for doc in cuts(key))

    @cache
    def grade(source, target):
        g = [score(u, v) for u, v in zip(cuts(source), cuts(target), strict=True)]
        return (
            int(all(ok and mm is not None and mm <= 3 for ok, _, mm in g)),
            g[0][2],
            g[1][2],
        )

    rows = []
    for i, n in enumerate(mid):
        for ed in (0, 1):
            for side in SIDES:
                wanted = ed, side, n
                base = lookup[ed, side, i]
                bound = sig(wanted)
                passing = []
                for label, key in rep.items():
                    r, e = sig(key)
                    if wide(r, bound[0], e, bound[1]) <= 3 and grade(key, wanted)[0]:
                        passing.append(label)
                selected = base if base in passing or not passing else min(passing)
                packed = unpack_unilateral_edit(
                    pack_unilateral_edit(side, ed, n, bounds), bounds
                )[2]
                for method, key, label in (
                    ("nearest", rep[base], base),
                    ("verified", rep[selected], selected),
                    ("uniform", (ed, side, packed), None),
                ):
                    ok, r, e = grade(key, wanted)
                    rows.append(
                        {
                            "rank": rank,
                            "source_edition": ed,
                            "side": side,
                            "interval": i,
                            "length": n,
                            "method": method,
                            "available_labels": len(rep),
                            "passing_labels": len(passing),
                            "label": label,
                            "joint": ok,
                            "repair_mm": r,
                            "edit_mm": e,
                        }
                    )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("verify")
    t.add_argument("gid")
    t.add_argument("folder", type=Path)
    t.add_argument("values", type=Path)
    t = sub.add_parser("trial")
    for name in ("data", "cohort", "library", "overlay", "out"):
        t.add_argument(name, type=Path)
    a = p.parse_args()
    if a.action == "verify":
        verify(a)
    else:
        run(a)
