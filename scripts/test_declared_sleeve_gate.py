"""Test a known gather exemption in the same repair/edit engine on real published sleeves."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize
from test_published_sleeves_frozen_v2 import roster
from test_selective_sleeve_edit import score_cut
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    proto = read(a.frozen / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Different source registration")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registration": proto["source"],
            "cases": digest(a.frozen / "protocol.json"),
            "script": digest(Path(__file__)),
            "policy": "declared gathered seam bypasses equalization; declared plain seam uses the common equality repair; same selective edit",
        },
    )
    cases = {
        (r["rank"], r["history"], r["condition"]): r for r in proto["cases"].values()
    }
    rows = []
    for n, h, c, _ in roster(a):
        if n > a.ranks:
            continue
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        src = folder / (folder.name + "_specification.json")
        if digest(src) != c["spec"]:
            raise ValueError("Different source paper")
        ref = load_garmentcode(read(src))
        gather = h == "gather"
        target = (
            load_garmentcode(native_spec(c["gid"], folder, min(1.2, c["truth"] + 0.05)))
            if gather
            else ref
        )
        arm = (
            10
            * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        for cond in ("intact", "substituted"):
            r = cases[n, h, cond]
            inc = Path(r["receipt"])
            if r["paper_digest"] != digest(inc):
                raise ValueError("Different received paper")
            with TemporaryDirectory(dir=a.out) as td:
                cut = inc
                if not gather:
                    cut = Path(td) / "plain.json"
                    bits = width(arcs(load_garmentcode(read(inc))))
                    repair(inc, "0" * bits, arm, cut, consistent=False)
                edit = Path(td) / "edited.json"
                emphasize(cut, arm, edit, gather)
                rp, rs = score_cut(cut, ref, True)
                ed, es = score_cut(edit, target, True)
                prev, old_status = score_cut(inc, ref, True)
                rows.append(
                    {
                        "rank": n,
                        "history": h,
                        "condition": cond,
                        "input_pass": prev,
                        "input_status": old_status,
                        "kept": int(cut.read_bytes() == inc.read_bytes()),
                        "repair": rp,
                        "repair_status": rs,
                        "edit": ed,
                        "edit_status": es,
                        "joint": rp * ed,
                    }
                )
    if len(rows) != 4 * a.ranks:
        raise ValueError("Incomplete known-class comparison")
    save(a.out / f"scores{a.ranks}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("dataset", "study", "frozen", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--ranks", choices=(1, 41), type=int, default=41)
    run(p.parse_args())
