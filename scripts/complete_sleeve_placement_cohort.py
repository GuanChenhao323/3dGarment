"""Score every registered garment and account for missing native seam vertices."""

import argparse
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import table
from test_received_sleeve_placement import trial
from test_shared_sleeve_reach_families import save


def unavailable(exc):
    frames = traceback.extract_tb(exc.__traceback__)
    missing_global = (
        isinstance(exc, KeyError)
        and isinstance(exc.args[0], tuple)
        and any(
            Path(f.filename).name == "calibrate_full_sleeve_edges.py"
            and f.name == "ordered_curves"
            for f in frames
        )
    )
    return missing_global or (
        isinstance(exc, ValueError)
        and str(exc)
        in (
            "Incomplete ordered seam",
            "Could not identify distal sleeve seam",
            "Expected eight material edges",
        )
    )


def main(a):
    stamp = read(a.previous / "protocol.json")
    for name, p in (
        ("reg", a.study / "registration.json"),
        ("evidence", a.study / "four/scores.csv"),
        ("script", Path(__file__).with_name("test_received_sleeve_placement.py")),
    ):
        if stamp[name] != digest(p):
            raise ValueError("Changed frozen placement protocol")
    a.out.mkdir(exist_ok=True, parents=True)
    policy = dict(
        prior=digest(a.previous / "protocol.json"),
        driver=digest(Path(__file__)),
        missing="all eight ordered material edges required for every paired comparison",
    )
    record_json(a.out / "protocol.json", policy)
    cases = read(a.study / "registration.json")["cases"]
    choices = {
        int(r["rank"]): r
        for r in table(a.study / "four/scores.csv")
        if r["receipt"] == "excess" and r["policy"] == "diagonal"
    }
    scores = []
    coverage = []
    for rank, c in enumerate(cases, 1):
        old = a.previous / f"case_{rank}.json"
        dest = a.out / f"case_{rank}.json"
        if old.exists():
            obj = read(old)
            if any(obj[k] != stamp[k] for k in ("reg", "evidence", "script")):
                raise ValueError("Changed completed case")
            rows = obj["rows"]
            status = "complete"
        else:
            if not dest.exists():
                if abs(float(choices[rank]["truth"]) - c["truth"]) > 1e-10:
                    raise ValueError("Different inference case")
                try:
                    with TemporaryDirectory(dir=a.out) as td:
                        rows = trial(
                            c,
                            a.dataset.joinpath(*c["gid"].split("__")),
                            float(choices[rank]["choice"]),
                            Path(td),
                        )
                    status = "complete"
                except (KeyError, ValueError) as ex:
                    if not unavailable(ex):
                        raise
                    rows = []
                    status = f"unavailable: {ex}"
                record_json(dest, dict(**policy, rows=rows, status=status))
            obj = read(dest)
            if any(obj[k] != v for k, v in policy.items()):
                raise ValueError("Changed continuation")
            rows, status = obj["rows"], obj["status"]
        if rows and len(rows) != 21:
            raise ValueError("Partial comparison")
        scores.extend(dict(rank=rank, ordinal=c["ordinal"], **r) for r in rows)
        coverage.append(dict(rank=rank, ordinal=c["ordinal"], status=status))
    save(a.out / "coverage.csv", coverage)
    if scores:
        save(a.out / "scores.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "previous", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
