"""Trace each activated short-sleeve correction against its authored edited seam difference."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from probe_program_cap_ambiguity import canonical
from redistribute_sleeve_cap_segments import redistribute
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_shared_sleeve_reach_families import save
from transfer_sleeve_witnesses import cap_edges


def run(a):
    cases = read(a.study / "registration.json")["cases"]
    candidates = [
        r for r in table(a.scores) if r["rule"] == "protect_short" and int(r["changed"])
    ]
    choices = {
        int(r["rank"]): float(r["choice"])
        for r in table(a.study / "four/scores.csv")
        if r["receipt"] == "excess" and r["policy"] == "diagonal"
    }
    rows = []
    for row in candidates:
        rank = int(row["rank"])
        c = cases[rank - 1]
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        params = folder / (sid + "_design_params.yaml")
        if digest(params) != c["design"]:
            raise ValueError("Source changed")
        q = c["truth"]
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        with TemporaryDirectory(dir=a.study) as td:
            w = Path(td)
            first = w / "first.json"
            if row["origin"] == "native":
                first.write_text(json.dumps(native_spec(c["gid"], folder, q)))
            else:
                src = w / "receipt.json"
                src.write_text(json.dumps(native_spec(c["gid"], folder, 1.2)))
                edit_file(
                    src, first, arm, choices[rank], absolute=True, program_bounds=True
                )
            prev = read(first)
            next_path = w / "next.json"
            edit_file(first, next_path, arm, 1.1)
            baseline = read(next_path)
            updated, audit = redistribute(
                baseline, "protect_short", piecewise=True, prior=prev
            )
            names = {r["panel"] for r in audit if r["applied"]}
            if len(names) != int(row["changed"]):
                raise ValueError("Different activated panels")
            before, base, after, target = map(
                load_garmentcode,
                (prev, baseline, updated, native_spec(c["gid"], folder, 1.1 * q)),
            )
            prime = list(cap_edges(canonical(target)).values())
            primaries = {s for s, t in prime}
            torsos = {t[0] for s, t in prime}
            flattened = 0
            for st in target.stitches:
                for s, t in ((st.a, st.b), (st.b, st.a)):
                    if s[0] not in names or s in primaries or t[0] not in torsos:
                        continue

                    def gap(p):
                        return p.edge(s).length() - p.edge(t).length()

                    truth = gap(target)
                    value = gap(after)
                    flattened += abs(truth) > 3 and abs(value) <= 3
                    rows.append(
                        dict(
                            rank=rank,
                            origin=row["origin"],
                            panel=s[0],
                            before=gap(before),
                            inherited=gap(base),
                            corrected=value,
                            target=truth,
                            signed_target_error_before=gap(base) - truth,
                            signed_target_error_after=value - truth,
                            dist_to_threshold_mm=abs(abs(truth) - 3),
                        )
                    )
            if flattened != int(row["flattened"]):
                raise ValueError("Failed crossed-threshold replay")
    if rows:
        save(a.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "scores", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
