"""Compare every regenerated row against the sealed pre-migration payload."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import band_count_shortlist as short

OLD = "84f9cea3e9e0a0267dd388ed988b0a0319c1ffd4b6e408f1e933776a24098717"


def verify(root):
    store = short.store
    store.old.private(root)
    a = root / "band_count_shortlist"
    b = root / short.STUDY
    x = store.old.bind(a, OLD)
    y = store.old.bind(b, digest(b / "all/done.json"))
    prior = read(a / "protocol.json")
    if read(b / "protocol.json") != {**prior, "code": digest(Path(short.__file__))}:
        raise ValueError("Different protocol")
    if digest(a / "all/band_count_shortlist.csv") != digest(
        b / "all/band_count_shortlist.csv"
    ):
        raise ValueError("Changed table")
    n = 0
    for i in range(1, 501):
        new = store.old.checked(b, y, i)
        file = f"case_{i:03d}.json"
        if digest(a / file) != x[file]:
            raise ValueError("Original hash mismatch")
        old = read(a / file)
        if old.get("position"):
            if old["source"] != "new":
                raise ValueError("Unknown solver")
            old["solver_origin"] = old["source"]
            n += 1
        elif old["source"] != digest(a / "protocol.json"):
            raise ValueError("Bad original source")
        old["source"] = digest(b / "protocol.json")
        if old != new:
            raise ValueError("Payload drift")
    if n != 6:
        raise ValueError("Different count")
    print(
        "500 payloads identical including six solver outputs",
        digest(b / "all/done.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
