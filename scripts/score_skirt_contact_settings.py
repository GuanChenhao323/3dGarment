"""Evaluate the registered contact replay using native and independent triangle checks."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from test_selective_skirt_measurement import choose_lower


def run(root, replay):
    sid = read(replay / "protocol.json")["id"]
    original = root / "independent_triangles.json"
    changed = replay / "triangles.json"
    meshes = {**read(original)["results"], **read(changed)["results"]}
    by_mode = {"original": [], "vertex_contacts": []}
    for row in read(replay / "summary.json")["rows"]:
        mode, role = row["mode"], row["role"]
        if mode == "vertex_contacts":
            folder = replay / role
        else:
            folder = root / ("form90/90" if role == "targets" else role.replace("ref_", "diagnostic_")) / sid
        path = (folder / row["arm"] / row["repeat"] / "result.json").resolve()
        mesh = meshes[str(path)]
        if mesh["mesh"] != digest(Path(read(path)["drape"]["final_mesh"])):
            raise ValueError("Triangle check does not match the solver output")
        by_mode[mode].append(dict(row, valid=row["clean"] and mesh["triangle_pairs"] == 0))
    eligible = {(x["truth"], str(x["repeat"])): x["supplied_joint"]
                for x in read(root / "targets" / sid / "trace.json")["observations"]}
    rows = []
    for mode, examples in by_mode.items():
        for material in ("ref_0", "ref_15"):
            refs = {x["arm"]: x for x in examples if x["role"] == material}
            if set(refs) != {"keep", "undo"}:
                raise ValueError("Missing candidate")
            for target in (x for x in examples if x["role"] == "targets"):
                arm, repeat = target["arm"], target["repeat"]
                valid = target["valid"] and all(x["valid"] for x in refs.values())
                choices = {}
                for bias in (-10, 0, 10):
                    tape = 10 * round(target["mm"] / 10) + bias
                    choices[str(bias)] = choose_lower({k: abs(v["mm"] - tape) for k, v in refs.items()})
                joint = eligible[arm, repeat] and choices["0"] == arm
                rows.append({"mode": mode, "material": material, "truth": arm, "repeat": repeat,
                             "choices": choices, "joint": joint, "strict": valid and joint,
                             "strict_bias10": valid and joint and all(v == arm for v in choices.values())})
    if len(rows) != 16:
        raise ValueError("Incomplete contact control")
    return {"id": sid, "source": digest(Path(__file__)), "original_mesh_audit": digest(original),
            "new_mesh_audit": digest(changed), "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--replay", type=Path, help="Per-design replay directory for a multi-design study")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    save(a.out, run(a.study, a.replay or a.study / "vertex_contacts"))
