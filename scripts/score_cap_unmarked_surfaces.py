"""Compare executable sleeve actions to a complete unmarked surface in the body frame."""

import argparse
import hashlib
from pathlib import Path

from compare_drape_surfaces import directed, read_surface
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read


def score_case(gid, case, references, candidates):
    meshes, seeds = {}, {}
    sid = gid.split("__")[-1]
    for arm in ("plain", "gather", "keep", "repair"):
        source = references if arm in ("plain", "gather") else candidates
        for i in range(2):
            key = arm + str(i)
            rec = read(source / sid / arm / str(i) / "result.json")
            if rec["protocol"]["id"] != gid or rec["protocol"]["repeat"] != i:
                raise ValueError("Changed simulation identity")
            if rec.get("failure"):
                continue
            mesh = Path(rec["drape"]["final_mesh"])
            if digest(mesh) != case["renders"][key]["mesh"]:
                raise ValueError("Surface differs from registered image mesh")
            meshes[key] = read_surface(mesh, 10)
            seed = hashlib.sha256((gid + "/" + key).encode()).digest()[:4]
            seeds[key] = int.from_bytes(seed, "big")
    costs = {}
    for kind in ("plain", "gather"):
        for i in range(2):
            target = kind + str(i)
            for j in range(2):
                row = {}
                for arm in ("keep", "repair"):
                    action = arm + str(j)
                    if target not in meshes or action not in meshes:
                        continue
                    # Reuse source samples whenever the destination changes.
                    row[arm] = (
                        sum(
                            directed(meshes[a], meshes[b], 20000, seeds[a])["mean_mm"]
                            for a, b in ((target, action), (action, target))
                        )
                        / 2
                    )
                expected = "keep" if kind == "gather" else "repair"
                row["correct"] = (
                    len(row) == 2
                    and row[expected] < row["repair" if kind == "gather" else "keep"]
                )
                costs[target + "_vs_" + str(j)] = row
    return costs


def run(a):
    groups = read(a.images / "summary.json")
    p = read(a.images / "protocol.json")
    if (p["reference"], p["candidate"]) != tuple(
        digest(path / "summary.json") for path in (a.references, a.candidates)
    ):
        raise ValueError("Changed simulation roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "images": digest(a.images / "summary.json"),
            "source": digest(Path(__file__)),
            "distance": digest(Path(__file__).with_name("compare_drape_surfaces.py")),
            "samples_per_direction": 20000,
        },
    )
    passed = []
    for gid, case in groups.items():
        file = a.out / (gid.split("__")[-1] + ".json")
        if not file.exists():
            record_json(
                file,
                {
                    "id": gid,
                    "distances_mm": score_case(gid, case, a.references, a.candidates),
                },
            )
        result = read(file)
        if result["id"] != gid or len(result["distances_mm"]) != 8:
            raise ValueError("Incomplete design record")
        passed.append([v["correct"] for v in result["distances_mm"].values()])
    record_json(
        a.out / "summary.json",
        {
            "total": len(groups),
            "garments": sum(map(all, passed)),
            "contrasts": sum(map(sum, passed)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "references", "candidates", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
