"""Check the estimated drape correction on archived simulations of the executed midpoint."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import yaml
from bound_sleeve_tape import load
from calibrate_connected_sleeve_tape import connected_lengths
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import registered_spec
from localize_sleeve_damage import digest
from score_continuous_fullness_edits import editing_functions
from test_draped_underarm_tape import outer_key, tape, underarm_key


def run(a):
    a.references = a.root / "references"
    raw = {k: load(a.scores / (k + "_tape.csv")) for k in ("underarm", "outer")}
    for cohort, folder, mid in (
        ("original", "field_interior_replay", "executable_fullness_reference_native"),
        (
            "replication",
            "midpoint_replication/fields",
            "midpoint_replication/executable",
        ),
    ):
        a.fields = a.root / folder
        for rank, gid in enumerate(read(a.fields / "protocol.json")["cases"], 1):
            ex, _, _ = editing_functions(a, gid)
            sid = gid.split("__")[-1]
            parent = a.root / mid / sid
            path = parent / (sid + "_specification.json")
            spec = registered_spec(path, ex(1.1)[0])
            body = a.dataset.joinpath(*gid.split("__"), sid + "_body_measurements.yaml")
            arm = 10 * yaml.safe_load(body.read_text())["body"]["arm_length"]
            src = ex(1.2)[0]
            lower = underarm_key(src, arm)
            keys = {"underarm": lower, "outer": outer_key(src, lower)}
            flat = connected_lengths(spec, keys)
            for name, key in keys.items():
                targets = [
                    r
                    for k, r in raw[name].items()
                    if k[:2] == (cohort, str(rank)) and float(k[2]) == 1.1
                ]
                if len(targets) != 2:
                    raise ValueError("Missing independent native midpoint")
                r = targets[0]
                correction = mean(
                    float(r[f"draped_{end}_mm"]) - float(r[f"flat_{end}_mm"])
                    for end in ("low", "high")
                )
                for i in range(2):
                    stamp = {
                        "cut": digest(path),
                        "solver": digest(a.config),
                        "texture": digest(a.texture),
                        "repeat": i,
                    }
                    observed = tape(parent, sid, key, i, stamp, None)
                    yield {
                        "cohort": cohort,
                        "design": rank,
                        "seam": name,
                        "repeat": i,
                        "flat_mm": flat[name],
                        "predicted_mm": flat[name] + correction,
                        "measured_mm": observed,
                        "native_mean_mm": mean(float(t["length_mm"]) for t in targets),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "config", "texture", "scores", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 32:
        raise ValueError("Incomplete direct drape replay")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
