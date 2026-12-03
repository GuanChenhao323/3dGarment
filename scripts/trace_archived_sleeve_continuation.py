"""Trace four receipts on the registered 24 designs, preserving the original full-pattern grade."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from archived_sleeve_ratio import bounds, decode, encode, joins
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from redistribute_sleeve_cap_segments import redistribute
from resolve_plain_sleeve_reach import table
from test_shared_sleeve_reach_families import save
from test_three_sleeve_actions import measure
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def grade(spec, target):
    pat = load_garmentcode(spec)
    _, edges = joins(target)
    active = {p for (p, i), _ in edges.values()}
    seg = {}
    for label, names in (("sleeve", active), ("other", set(pat.panels) - active)):

        def subset(p, names=names):
            return replace(p, panels={k: p.panels[k] for k in sorted(names)})

        seg[label] = contour_bounds(subset(pat), subset(target))
    g = measure(spec, target, 1)
    return {
        "sleeve_mm": seg["sleeve"]["high"],
        "other_mm": seg["other"]["high"],
        "sleeve_ok": seg["sleeve"]["within"],
        "other_ok": seg["other"]["within"],
        "cap_mm": g["max_cap_error_mm"],
        "lost": g["lost_joins"],
        "full": int(all(f["within"] for f in seg.values()) and g["cap_and_joins"]),
    }


def run(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    ref = {
        (int(r["rank"]), r["view"], r["method"]): r
        for r in table(a.frozen)
        if r["method"] == "exact_archive"
        or (r["method"] == "compatible_center" and r["bits"] == "3")
    }
    if len(cases) != 24 or len(ref) != 192:
        raise ValueError("Unexpected official roster or grades")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registration": digest(reg),
            "frozen": digest(a.frozen),
            "trace": digest(Path(__file__)),
            "controls": {
                f: digest(Path(__file__).with_name(f + ".py"))
                for f in (
                    "redistribute_sleeve_cap_segments",
                    "edit_received_sleeve_fullness",
                    "archived_sleeve_ratio",
                    "bound_pattern_contour_distance",
                )
            },
        },
    )
    signature = digest(a.out / "protocol.json")
    rows = []
    for rank, c in enumerate(cases, 1):
        dest = a.out / f"rank{rank}.json"
        if not dest.exists():
            gid = c["gid"]
            folder = a.dataset.joinpath(*gid.split("__"))
            stem = folder.name
            src = folder / (stem + "_specification.json")
            if (
                digest(src) != c["spec"]
                or digest(folder / (stem + "_design_params.yaml")) != c["design"]
            ):
                raise ValueError("Source changed")
            truth = c["truth"]
            arm = (
                10
                * yaml.safe_load(
                    (folder / (stem + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            target = load_garmentcode(read(src))
            native = native_spec(gid, folder, truth)
            fresh = load_garmentcode(native)
            future = load_garmentcode(native_spec(gid, folder, 1.1 * truth))
            symbol = encode(src)
            qexact = ratio(canonical(target))
            saved = []
            for view, factor in (
                ("released", None),
                ("native_intact", truth),
                ("excess", 1.2),
                ("equalized", 1.0),
            ):
                with TemporaryDirectory(dir=a.out) as t:
                    w = Path(t)
                    incoming = src
                    if factor is not None:
                        incoming = w / "received.json"
                        incoming.write_text(
                            json.dumps(
                                native
                                if view == "native_intact"
                                else native_spec(gid, folder, factor)
                            )
                        )
                    p = load_garmentcode(read(incoming))
                    _, edges = joins(p)
                    lengths = [
                        (p.edge(s).length(), p.edge(t).length())
                        for s, t in edges.values()
                    ]
                    cache = {}
                    for method, q in (
                        (
                            "exact_archive",
                            None
                            if all(abs(s - qexact * t) <= 3 for s, t in lengths)
                            else qexact,
                        ),
                        ("compatible_center", decode(bounds(3), symbol, lengths)),
                    ):
                        if q not in cache:
                            cut = incoming
                            if q is not None:
                                cut = w / (method + "_repair.json")
                                edit_file(
                                    incoming,
                                    cut,
                                    arm,
                                    q,
                                    absolute=True,
                                    program_bounds=True,
                                )
                            repaired = read(cut)
                            nxt = w / (method + "_next.json")
                            edit_file(cut, nxt, arm, 1.1)
                            edited = read(nxt)
                            protected, audit = redistribute(
                                edited, "protect_short", piecewise=True, prior=repaired
                            )
                            cache[q] = (
                                {
                                    "repair_release": grade(repaired, target),
                                    "repair_redraft": grade(repaired, fresh),
                                    "edit": grade(edited, future),
                                    "edit_protect": grade(protected, future),
                                },
                                sum(bool(r["applied"]) for r in audit),
                            )
                        grades, n = cache[q]
                        frozen = ref[rank, view, method]
                        if (
                            grades["repair_release"]["full"],
                            grades["edit"]["full"],
                            int(q is None),
                        ) != tuple(int(frozen[k]) for k in ("repair", "edit", "kept")):
                            raise ValueError(
                                f"Original chain differs: {rank} {view} {method}"
                            )
                        saved.extend(
                            dict(
                                rank=rank,
                                view=view,
                                method=method,
                                phase=k,
                                protected_panels=n if k == "edit_protect" else 0,
                                **v,
                            )
                            for k, v in grades.items()
                        )
            record_json(dest, {"protocol": signature, "rows": saved})
        obj = read(dest)
        if obj["protocol"] != signature or len(obj["rows"]) != 32:
            raise ValueError("Wrong cached trace")
        rows.extend(obj["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "study", "frozen", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
