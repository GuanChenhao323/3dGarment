"""Read declared sleeve class from source-only seam measurements at three measurement resolutions."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from sleeve_source_seam_measurements import features
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    reg = a.study / "registration.json"
    meta = read(reg)
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / "protocol.json"
    record_json(
        p,
        {
            "reg": digest(reg),
            "code": digest(Path(__file__)),
            "measurement": "round each seam length separately, then sum signed excess per four panel halves",
        },
    )
    sig = digest(p)
    rows = []
    for n, c in enumerate(meta["cases"], 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            gid = c["gid"]
            folder = a.dataset.joinpath(*gid.split("__"))
            sid = folder.name
            release = folder / (sid + "_specification.json")
            if (digest(release), digest(folder / (sid + "_design_params.yaml"))) != (
                c["spec"],
                c["design"],
            ):
                raise ValueError("Changed registered design")
            docs = {
                "plain": native_spec(gid, folder, 1.0),
                "gather": native_spec(gid, folder, c["truth"]),
                "released_gather": read(release),
            }
            r = [
                dict(rank=n, source=h, gather=int(h != "plain"), **f)
                for h, doc in docs.items()
                for f in features(load_garmentcode(doc))
            ]
            record_json(dest, {"protocol": sig, "rows": r})
        old = read(dest)
        if len(old["rows"]) != 18 or old["protocol"] != sig:
            raise ValueError("Incomplete readings")
        rows.extend(old["rows"])
    save(a.out / "readings.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
