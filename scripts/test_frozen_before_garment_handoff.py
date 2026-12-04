"""Store a frozen decision on an intact source, then execute it on both registered receipts."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from execute_published_sleeve_photo_decisions import encoded
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize
from sleeve_source_seam_measurements import calibrated_class
from test_published_sleeves_frozen_v2 import roster
from test_selective_sleeve_edit import score_cut
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    proto = read(a.frozen / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed roster")
    cases = {
        (r["rank"], r["history"], r["condition"]): r for r in proto["cases"].values()
    }
    scored = {}
    for file in ("scores.csv", "ease_scores.csv"):
        with (a.frozen / file).open() as stream:
            for r in csv.DictReader(stream):
                scored[int(r["rank"]), r["history"], r["condition"], r["method"]] = r
    rows = []
    for n, h, c, _ in roster(a):
        f = a.dataset.joinpath(*c["gid"].split("__"))
        sid = f.name
        src = f / (sid + "_specification.json")
        if digest(src) != c["spec"]:
            raise ValueError("Changed source pattern")
        original = scored[n, h, "intact", "model_upper"]
        flag = original["selected"]
        flag = bool(int(flag)) if flag else None
        at_source = Path(cases[n, h, "intact"]["receipt"])
        if digest(at_source) != cases[n, h, "intact"]["paper_digest"]:
            raise ValueError("Changed inference source")
        src_pat = load_garmentcode(read(src))
        arm = (
            10 * load_yaml(f / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        ruler = calibrated_class(src_pat, 0.1)
        options = (
            ("archive_model", flag, original["emitted_symbol"] or None),
            (
                "archive_model_class_source_amount",
                flag,
                encoded(src, flag) if flag is not None else None,
            ),
            ("archive_ruler", ruler, encoded(src, ruler)),
        )
        ref = src_pat
        target = None
        for cond in ("intact", "substituted"):
            k = n, h, cond
            inc = Path(cases[k]["receipt"])
            if (
                digest(inc) != cases[k]["paper_digest"]
                or cases[k]["photo"] != cases[n, h, "intact"]["photo"]
            ):
                raise ValueError("Changed handoff")
            input_pat = load_garmentcode(read(inc))
            bits = width(arcs(input_pat))
            cache = {}
            for m, policy in (
                ("archived_class", (h == "gather", encoded(src, h == "gather"))),
                (
                    "received_ruler",
                    (
                        calibrated_class(input_pat, 0.1),
                        encoded(inc, calibrated_class(input_pat, 0.1)),
                    ),
                ),
            ):
                s = scored[n, h, cond, m]
                cache[policy] = tuple(int(s[x]) for x in ("repair", "edit", "joint"))
            for m in (
                "model_upper",
                "bit_midrange",
                "bit_model_upper",
                "bit_received_ratio",
            ):
                s = scored[n, h, cond, m]
                if s["selected"] and s["emitted_symbol"]:
                    key = bool(int(s["selected"])), s["emitted_symbol"]
                    values = tuple(int(s[x]) for x in ("repair", "edit", "joint"))
                    if key in cache and values != cache[key]:
                        raise ValueError("Inconsistent executed paper")
                    cache[key] = values
            for m, flag, msg in options:
                supported = msg is not None and len(msg) == bits
                reuse = int((flag, msg) in cache)
                if not supported:
                    result = (0, 0, 0)
                elif reuse:
                    result = cache[flag, msg]
                else:
                    if target is None:
                        target = (
                            ref
                            if h == "plain"
                            else load_garmentcode(
                                native_spec(c["gid"], f, min(1.2, c["truth"] + 0.05))
                            )
                        )
                    with TemporaryDirectory(dir=a.frozen) as tmp:
                        cut, ed = Path(tmp) / "cut.json", Path(tmp) / "edit.json"
                        repair(inc, msg, arm, cut, consistent=False)
                        emphasize(cut, arm, ed, flag)
                        rp = score_cut(cut, ref, True)[0]
                        ep = score_cut(ed, target, True)[0]
                        result = rp, ep, rp * ep
                    cache[flag, msg] = result
                rows.append(
                    {
                        "rank": n,
                        "history": h,
                        "condition": cond,
                        "method": m,
                        "bits": len(msg) if msg else None,
                        "selected": int(flag) if flag is not None else None,
                        "supported": int(supported),
                        "correct": int(flag is not None and flag == (h == "gather")),
                        "reused": reuse,
                        "repair": result[0],
                        "edit": result[1],
                        "joint": result[2],
                    }
                )
    save(a.frozen / "source_model_archive.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
