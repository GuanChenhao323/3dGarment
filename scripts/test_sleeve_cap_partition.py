"""Grade three material repartition rules on the same sleeve edits, with geometry held fixed."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from transfer_sleeve_witnesses import cap_edges
from redistribute_sleeve_cap_segments import redistribute
from resolve_plain_sleeve_reach import bounds_score, table
from sewable.core.pattern import load_garmentcode
from test_shared_sleeve_reach_families import save


def secondary_mismatches(pat, target):
    caps = list(cap_edges(canonical(target)).values())
    primaries = {s for s, t in caps}
    sleeves = {s[0] for s, t in caps}
    bodies = {t[0] for s, t in caps}
    count = flattened = 0
    for stitch in target.stitches:
        for s, t in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
            if s[0] not in sleeves or s in primaries or t[0] not in bodies:
                continue
            if abs(target.edge(s).length() - target.edge(t).length()) > 3:
                count += 1
                flattened += int(abs(pat.edge(s).length() - pat.edge(t).length()) <= 3)
    return count, flattened


def run(a):
    protocol = a.study / "registration.json"
    cases = read(protocol)["cases"]
    a.output.mkdir(exist_ok=True, parents=True)
    stamp = dict(
        reg=digest(protocol),
        code=digest(Path(__file__)),
        method=digest(Path(__file__).with_name("redistribute_sleeve_cap_segments.py")),
        mode=a.mode,
        piecewise=a.piecewise,
    )
    record_json(a.output / "protocol.json", stamp)
    evidence = table(a.study / "four" / "scores.csv")
    rows = []
    for rank, c in enumerate(cases, 1):
        if a.mode == "witness" and rank != 13:
            continue
        dest = a.output / f"case_{rank}.json"
        if not dest.exists():
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            sid = folder.name
            params = folder / (sid + "_design_params.yaml")
            if digest(params) != c["design"]:
                raise ValueError("Different source")
            q = c["truth"]
            length = yaml.safe_load(params.read_text())["design"]["sleeve"]["length"][
                "v"
            ]
            arm = (
                10
                * yaml.safe_load(
                    (folder / (sid + "_body_measurements.yaml")).read_text()
                )["body"]["arm_length"]
            )
            if a.mode == "witness":
                fam = read(a.study / "families_f5014ab" / f"case_{rank}.json")[
                    "summary"
                ]
                lengths = (fam["low"], (fam["low"] + fam["high"]) / 2, fam["high"])
            else:
                lengths = (length,)
            est = float(
                next(
                    r["choice"]
                    for r in evidence
                    if r["rank"] == str(rank)
                    and r["receipt"] == "excess"
                    and r["policy"] == "diagonal"
                )
            )
            results = []
            for i, k in enumerate(lengths):

                def draft(f):
                    return native_spec(
                        c["gid"], folder, f, length_multiplier=k / length
                    )

                target = load_garmentcode(draft(q * 1.1))
                with TemporaryDirectory(dir=a.output) as td:
                    w = Path(td)
                    src = w / "source.json"
                    src.write_text(json.dumps(draft(1.2)))
                    for origin, coef in (("native", q), ("estimated", est)):
                        first = w / (origin + ".json")
                        if origin == "native":
                            first.write_text(json.dumps(draft(q)))
                        else:
                            edit_file(
                                src,
                                first,
                                arm,
                                coef,
                                absolute=True,
                                program_bounds=True,
                            )
                        nxt = w / (origin + "_edit.json")
                        edit_file(first, nxt, arm, 1.1)
                        candidate = read(nxt)
                        for rule in (
                            "inherited",
                            "proportional",
                            "equal_short",
                            "limit_short",
                            "protect_short",
                        ):
                            result, audit = (
                                (candidate, [])
                                if rule == "inherited"
                                else redistribute(
                                    candidate,
                                    rule,
                                    piecewise=a.piecewise,
                                    prior=read(first),
                                )
                            )
                            err, cap, lost, passed = bounds_score(result, target)
                            unequal, flattened = secondary_mismatches(
                                load_garmentcode(result), target
                            )
                            results.append(
                                dict(
                                    setting=i,
                                    origin=origin,
                                    rule=rule,
                                    contour_mm=err,
                                    cap_mm=cap,
                                    lost=lost,
                                    target_unequal=unequal,
                                    flattened=flattened,
                                    passed=passed,
                                    candidate_panels=len(audit),
                                    changed=sum(x["applied"] for x in audit),
                                    deviation_mm=max(
                                        (
                                            x.get("deviation_mm", 0.0)
                                            for x in audit
                                            if x["applied"]
                                        ),
                                        default=0.0,
                                    ),
                                    total_change_mm=max(
                                        (
                                            x.get("total_change_mm", 0.0)
                                            for x in audit
                                            if x["applied"]
                                        ),
                                        default=0.0,
                                    ),
                                    max_fit_mm=max(
                                        (x["reconstruction_mm"] for x in audit),
                                        default=None,
                                    ),
                                )
                            )
            record_json(dest, dict(**stamp, rows=results))
        cached = read(dest)
        if any(cached[k] != v for k, v in stamp.items()):
            raise ValueError("Stale partition study")
        rows.extend(dict(rank=rank, **r) for r in cached["rows"])
        if a.pilot:
            return
    save(a.output / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--mode", choices=("witness", "natural"), required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--piecewise", action="store_true")
    run(p.parse_args())
