"""Recover a missing plain sleeve from a uniform gathered receipt with bounded length evidence."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_unilateral_source_collisions import replace_side, without_placements
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from repair_mirrored_sleeve_sides import mirror
from resolve_plain_sleeve_reach import right_front
from summarize_complete_published_frozen import read as table
from test_archived_sleeve_reach import evidence
from test_authored_asymmetric_sleeves import HIGH, LATER, edit, native
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def process(a, n, h, c, reference, tmp):
    folder = a.dataset.joinpath(*c["gid"].split("__"))
    cfg = folder / (folder.name + "_design_params.yaml")
    if digest(cfg) != c["design"]:
        raise ValueError("Changed native design")
    d = load_yaml(cfg)["design"]
    arm = (
        10
        * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
            "arm_length"
        ]
    )
    uniform = native(c["gid"], folder, d, HIGH, HIGH)
    for plain, full in (("left", "right"), ("right", "left")):

        def original(q, full=full):
            return native(
                c["gid"],
                folder,
                d,
                q if full == "left" else 1.0,
                q if full == "right" else 1.0,
            )

        src = original(HIGH)
        future = load_garmentcode(original(LATER))
        target = load_garmentcode(src)
        incoming = without_placements(replace_side(src, uniform, plain))
        proxy = mirror(incoming, plain)
        clean_proxy = mirror(src, plain)
        reach = right_front(load_garmentcode(clean_proxy), arm)
        if reach is None:
            raise ValueError("Plain source measurement unavailable")
        measured = reach[0]
        raw = tmp / "input.json"
        raw.write_text(json.dumps(proxy))
        for tol in (1e-4, 0.1):
            kw = {"absolute": True, "program_bounds": True, "floor_tolerance_mm": tol}
            mid = tmp / "mid.json"
            detail = edit_file(raw, mid, arm, 1.0, **kw)
            bounds = detail.get("right_sleeve_f", {}).get("interval_mm")
            uncertain = bounds is not None and bounds[1] - bounds[0] > 6
            for m in ("midpoint", "lower", "floor_bit", "rounded_mm"):
                interval = None
                bits = 0
                if uncertain and m != "midpoint":
                    if m == "floor_bit":
                        bits = 1
                        if measured <= 50.5:
                            interval = (50.0, 50.5)
                    else:
                        interval, bits, _ = evidence(
                            "always_floor" if m == "lower" else m, measured, *bounds
                        )
                candidate = read(mid)
                if interval:
                    out = tmp / "fixed.json"
                    edit_file(
                        raw,
                        out,
                        arm,
                        1.0,
                        plain_reach_range_mm=interval,
                        project_evidence=True,
                        **kw,
                    )
                    candidate = read(out)
                    out.unlink()
                fixed = replace_side(incoming, candidate, plain)
                edited = edit(fixed, "one_gather", full, arm, tmp)
                rp, ep = score(fixed, target), score(edited, future)
                if m == "midpoint" and tol == 1e-4:
                    old = reference[n, h, plain]
                    if (int(old["repair"]), int(old["edit"])) != (
                        rp["full"],
                        ep["full"],
                    ) or abs(float(old["repair_sleeve_mm"]) - rp["sleeve_mm"]) > 1e-6:
                        raise ValueError("Published asymmetric baseline changed")
                yield {
                    "rank": n,
                    "enrollment": h,
                    "plain_side": plain,
                    "method": m,
                    "tolerance": tol,
                    "extra_bits": bits,
                    "source_reach_mm": measured,
                    "bounds_lo": None if bounds is None else bounds[0],
                    "bounds_hi": None if bounds is None else bounds[1],
                    "repair": rp["full"],
                    "edit": ep["full"],
                    "joint": rp["full"] * ep["full"],
                    "repair_sleeve_mm": rp["sleeve_mm"],
                    "edit_sleeve_mm": ep["sleeve_mm"],
                    "repair_cap_mm": rp["cap_mm"],
                }
            mid.unlink()


def run(a):
    reg = read(a.frozen / "protocol.json")
    if reg["source"] != digest(a.study / "registration.json"):
        raise ValueError("Different roster")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": reg["source"],
            "script": digest(Path(__file__)),
            "original_test": digest(
                Path(__file__).with_name("test_damaged_asymmetric_sleeves.py")
            ),
        },
    )
    allrows = []
    for n, h, c, _ in roster(a):
        if a.only and a.only != f"{n}_{h}":
            continue
        dest = a.out / f"{n:02}_{h}.csv"
        prior = a.prior / dest.name
        if not dest.exists():
            ref = {
                (int(r["rank"]), r["enrollment"], r["damage"]): r
                for r in table(prior)
                if r["received"] == "11"
                and r["damage"] != "intact"
                and r["method"] == "declared_local"
            }
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td)
                path = tmp / "case.csv"
                save(path, list(process(a, n, h, c, ref, tmp)))
                path.replace(dest)
        allrows.extend(table(dest))
    if not a.only:
        with TemporaryDirectory(dir=a.out) as td:
            t = Path(td) / "all.csv"
            save(t, allrows)
            t.replace(a.out / "all.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "study", "frozen", "prior", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--only")
    run(p.parse_args())
