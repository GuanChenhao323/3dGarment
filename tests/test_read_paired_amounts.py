import json
import sys
from pathlib import Path

from sewable.gen.stitch_program import compact, targets
from tests.test_stitch_program import record

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from read_paired_amounts import grade, infer, reference, tables
from score_stitch_program import assess


def test_replacements_hold_roles_and_geometry():
    texts = targets(record())
    _, choices = infer(texts["program"], "program")
    _, blind = infer(texts["geometry"], "geometry")
    assert blind == {"measured": choices["measured"]}
    assert all(op[0] == "seam_equal" for op in blind["measured"])
    typed = choices["typed"]
    assert typed[1] == ["ease", ["a", 1], ["b", 1], 0]
    assert typed[2] == ["gather", ["b", 2], ["a", 2], 1.1]
    assert choices["original"][1][-1] == choices["read_gather"][1][-1] == 0.05
    assert choices["original"][2][-1] == choices["read_ease"][2][-1] == 1.25


def test_reversed_geometry_does_not_reverse_given_side():
    g = json.loads(targets(record())["program"])
    for v in g["panels"][0]["verts"]:
        v[0] *= 2
    _, choices = infer(compact(g), "program")
    assert choices["measured"][2][1] == ("a", 2)
    assert choices["typed"][2][1] == ["b", 2]
    assert choices["typed"][2][-1] == 1.1


def test_replay_and_failures():
    texts = targets(record())
    gt = reference(record())
    rows, trace = grade(texts["program"], "program", gt)
    rec = assess(1, "program", texts["program"], *gt)[0][2]
    assert all(
        rows["original"][k] == rec[k]
        for k in ("t2", "strict", "harm", "repair", "matched", "complete", "moved")
    )
    assert rows["original"]["joint"] == 1
    assert rows["typed"]["full_rule"] == 0
    assert max(v["max_l1_mm"] for v in trace["methods"].values()) <= 10.00001
    broken = grade("", "program", gt)[0]
    missing = grade(texts["geometry"], "program", gt)[0]
    assert missing["measured"] == rows["measured"]
    assert missing["original"]["relation_rejected"] == 1
    assert all(r["generation_rejected"] == 1 for r in broken.values())
    summary = tables([{"program": x} for x in (rows, broken, missing)])
    assert all(r["n"] == 3 for r in summary["scores"])
    assert all(r["higher"] + r["lower"] + r["tied"] == 3 for r in summary["pairs"])
