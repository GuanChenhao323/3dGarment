"""Round-trip tests with entirely synthetic geometry."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from sewable.core.constraints import ConstraintGraph
from sewable.pipeline.parse import load_any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from project_stitch_program import execute, project

EXAMPLE = ROOT / "examples" / "stitch_program"
SOURCE = EXAMPLE / "program.json"
REF = EXAMPLE / "reference.json"


@pytest.fixture
def scratch():
    with TemporaryDirectory() as d:
        yield Path(d)


def test_independent_grade_and_export(scratch):
    tmp_path = scratch
    out = tmp_path / "graded"
    result = execute(SOURCE, out, REF)
    checks = result["reference"]
    assert [checks[k]["strict"] for k in ("raw", "equal", "predicted")] == [0, 0, 1]
    assert checks["predicted"]["gather_repair"] == 1
    for method, row in result["requests"].items():
        assert row["within_3mm"] and row["exported_within_3mm"]
        assert row["seams"][0]["before_mm"] > 3
        assert 0 < row["max_l1_mm"] <= 10.00001
        p = load_any(out / (method + ".pattern.json"))
        assert p.panels["sleeve"].edges[0].kind == "quadratic"
        g = ConstraintGraph.load(out / (method + ".constraints.json"))
        assert not g.validate_against(p)
        assert g.constraints[0].type == (
            "gather" if method == "predicted" else "seam_equal"
        )
    assert not list(out.glob("declared*"))
    with pytest.raises(FileExistsError):
        execute(SOURCE, out)


def test_reference_changes_grade_only(scratch):
    tmp_path = scratch
    alt = tmp_path / "plain.json"
    alt.write_text(json.dumps(dict(json.loads(REF.read_text()), relations=[0])))
    expected = tmp_path / "without"
    assert "reference" not in execute(SOURCE, expected)
    for i, ref in enumerate([REF, alt]):
        out = tmp_path / str(i)
        grade = execute(SOURCE, out, ref)["reference"]
        assert grade["predicted"]["t2"] == 1 - i
        assert grade["equal"]["t2"] == i
        for path in expected.glob("*.json"):
            if path.name != "report.json":
                assert path.read_bytes() == (out / path.name).read_bytes()


@pytest.mark.parametrize("rel", [[], [False], [["gather", 2, 1.25]], [["ease", 0, -1]]])
def test_invalid_program_leaves_no_output(scratch, rel):
    tmp_path = scratch
    source = tmp_path / "invalid.json"
    source.write_text(json.dumps(dict(json.loads(SOURCE.read_text()), relations=rel)))
    with pytest.raises(ValueError):
        execute(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_wrong_long_side_cannot_be_fixed_in_budget():
    program = dict(json.loads(SOURCE.read_text()), relations=[["gather", 1, 1.25]])
    files, report = project(json.dumps(program))
    assert not report["predicted"]["within_3mm"]
    assert report["predicted"]["seams"][0]["operation"][1] == ["cuff", 0]
    assert "predicted.pattern.json" in files


def test_geometry_only():
    obj = json.loads(SOURCE.read_text())
    del obj["relations"]
    files, info = project(json.dumps(obj), "geometry")
    assert list(info) == ["equal"]
    assert (
        files["equal.pattern.json"]
        == project(SOURCE.read_text())[0]["equal.pattern.json"]
    )
    with pytest.raises(ValueError):
        project(json.dumps(obj))
