import pytest
from paired_endpoint import N, cohort, locked, paired
from predict_stitch_program import digest
from score_stitch_program import METHODS, blank

from tests.test_decode_paired_development import cases


def test_full_cohort():
    inputs = {"split": "test", "max_new_tokens": 8192, "cases": cases(N)}
    cohort(inputs, "test", 2000)
    with pytest.raises(ValueError):
        cohort(inputs, "val", 2000)
    with pytest.raises(ValueError):
        cohort(inputs, "test", 500)
    for k in ("design_id", "garment_id", "images", "rank"):
        changed = cases(N)
        changed[-1][k] = changed[0][k]
        with pytest.raises(ValueError):
            cohort({**inputs, "cases": changed}, "test", 2000)


def test_metadata_cannot_redirect(tmp_path):
    f = tmp_path / "reservation.json"
    f.write_text('{"n":2000}')
    sha = digest(f)
    assert locked(f, sha) == {"n": 2000}
    f.write_text('{"n":500}')
    with pytest.raises(ValueError):
        locked(f, sha)


def table():
    rows = []
    for rank in range(1, 6):
        for arm, methods in METHODS.items():
            for m in methods:
                r = blank(rank, arm, m)
                if rank != 5:
                    passes = int(
                        (arm == "program" and m == "predicted" and rank in (1, 2, 4))
                        or (arm == "geometry" and (m == "equal" or rank in (3, 4)))
                    )
                    r.update(
                        status="ok",
                        matched=1,
                        n_gt=1,
                        n_pred=1,
                        complete=1,
                        strict=passes,
                        t2=passes,
                    )
                rows.append(r)
    return rows


def test_pairing_keeps_rejections_and_uses_raw_control():
    _, result = paired(table()[::-1], 5)
    assert result["pass"] == {"program_predicted": 3, "geometry_raw": 2}
    assert result["exact"]["n10"] == 2 and result["exact"]["n01"] == 1
    assert result["difference"]["estimate"] == pytest.approx(0.2)
    assert result["difference"]["n_boot"] == 2000


def test_incomplete_or_impossible_outcomes():
    rows = table()
    for broken in (rows[:-1], rows + rows[:1], rows[1:] + rows[1:2]):
        with pytest.raises(ValueError):
            paired(broken, 5)
    for field, value in [
        ("status", "no_match"),
        ("solver_failed", 1),
        ("t0_fail", 1),
        ("t2", None),
        ("t2", 2),
        ("matched", 0),
    ]:
        rows = table()
        next(r for r in rows if r["t2"])[field] = value
        with pytest.raises(ValueError):
            paired(rows, 5)


def test_full_stream_blocks_missing_tail_then_retains_all_failures(
    tmp_path, monkeypatch
):
    """Synthetic input only. Exercise the real manifest, batch checks, grading and seals."""
    import hashlib
    from pathlib import Path
    from types import SimpleNamespace

    import paired_endpoint as ep
    import score_stitch_program as score
    from predict_stitch_program import batches, identity, read, record_json

    from sewable.gen.stitch_program import compact

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    home = tmp_path / "sim_outputs"
    study = home / "fake"
    hold = study / "holdout"
    hold.mkdir(parents=True)
    (study / "paired").mkdir()
    name = "sft/freeze_v2_len/sft.test.jsonl"
    ref = home / name
    ref.parent.mkdir(parents=True)
    records = [dict(x, split="test") for x in cases(N)]
    text = "".join(compact(x) + "\n" for x in records)
    (hold / "inputs.jsonl").write_text(text)
    reserve = {
        "sources": {name: digest(hold / "inputs.jsonl")},
        "inputs_sha256": digest(hold / "inputs.jsonl"),
        "split_sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    record_json(hold / "reservation.json", reserve)
    monkeypatch.setattr(ep, "RESERVATION", digest(hold / "reservation.json"))
    record_json(
        study / "paired/paired.json",
        {"splits": reserve["split_sha256"], "smoke": False, "max_new_tokens": 8192},
    )
    base = {"batch": ep.dev.BATCH}
    frozen = {
        "solver": digest(Path(score.__file__).with_name("solve_local_seam_graph.py")),
        "score": digest(Path(score.__file__)),
        "transfer": digest(Path("sewable/eval/sewability.py")),
        "reference": "development",
        **{a: {"arm": a, "weights": a} for a in ep.ARMS},
    }
    monkeypatch.setattr(ep, "preflight", lambda *_: (reserve, base, frozen))
    monkeypatch.setattr(ep.controls, "freeze", lambda _: ({"fit": ep.controls.FIT}, []))
    monkeypatch.setattr("grade_stitch_addresses.expected", lambda *_: {"fake": 1})
    monkeypatch.setattr(
        score, "reference", lambda _: (SimpleNamespace(stitches=[1]), None)
    )

    def emit(study, fits, out, arm, inputs, n):
        assert n == N
        path = out / arm
        path.mkdir()
        record_json(path / "protocol.json", {**read(out / "plan.json"), **frozen[arm]})
        stat = {
            "tokens": 0,
            "phase": ep.dev.Prefix(arm).phase,
            "dead_end": True,
            "complete": False,
        }
        for group in batches(inputs["cases"], ep.dev.BATCH):
            ranks = [x["rank"] for x in group]
            record_json(
                path / f"batch_{ranks[0]:04d}.json",
                {
                    "ranks": ranks,
                    "prompts": identity(group),
                    "raw": [""] * len(group),
                    "texts": [""] * len(group),
                    "diagnostics": [stat] * len(group),
                },
            )

    monkeypatch.setattr(ep.dev, "predict", emit)
    for arm in ep.ARMS:
        ep.main(study, None, None, arm)
    out = study / "reserved_e1"
    tail = out / "program/batch_1993.json"
    payload = tail.read_bytes()
    tail.unlink()
    with pytest.raises(FileNotFoundError, match="batch_1993"):
        ep.main(study, None, None, "grade")
    assert not (out / "decoded.json").exists()
    tail.write_bytes(payload)
    ref.write_text(text)
    import audit_harvest_eligibility as audit

    shard = home / "shards_full/shards"
    shard.mkdir(parents=True)
    splits = shard.parent / "splits.json"
    splits.write_text("{}")
    assert reserve["split_sha256"] == digest(splits)
    for j in range(3):
        with (shard / f"test-{j:05d}.jsonl").open("w") as f:
            for r in records[j::3]:
                f.write(
                    compact(
                        dict(r, id=r["garment_id"], pattern=r["rank"], constraints={})
                    )
                    + "\n"
                )
    fake = SimpleNamespace(from_json=lambda value: value)
    monkeypatch.setattr(audit, "Pattern", fake)
    monkeypatch.setattr(audit, "ConstraintGraph", fake)

    def check(index, graph, tol_mm):
        assert (out / "primary.json").exists() and (
            out / "controls_grade/all/done.json"
        ).exists()
        return {
            "structurally_valid": True,
            "tol_mm": tol_mm,
            "all_pass": index % 2 == 0,
            "n_stitches": 1,
            "by_type": {"seam_equal": {"fail": index % 2}},
        }

    monkeypatch.setattr(audit, "check_consistency", check)
    ep.main(study, None, None, "grade")
    sensitivity = read(out / "harvest_sensitivity.json")
    assert [r["n"] for r in sensitivity["table"]] == [N, N // 2, N // 2]
    assert [r["eligible"] for r in sensitivity["by_rank"]] == [0, 1] * (N // 2)
    result = read(out / "primary.json")
    assert result["exact"]["n"] == N and result["exact"]["p_exact"] == 1
    assert result["pass"] == {"program_predicted": 0, "geometry_raw": 0}
    assert len(read(out / "graded.json")["batches"]["geometry"]) == 250
    assert len(read(out / "controls_blind/all/done.json")["files"]) == N
    assert len(read(out / "controls_grade/all/done.json")["files"]) == N + 2
    assert (
        read(out / "controls_grade/case_2000.json")["results"]["geometry_procedure"][
            "generation_rejected"
        ]
        == 1
    )
    assert read(out / "grade/summary.json")["program_predicted"]["status"] == {
        "generation_rejected": N
    }
    from experiments.structure import audit_reader_paths as report

    monkeypatch.setattr(report, "TEST", digest(out / "plan.json"))
    receipt = digest(out / "harvest_sensitivity.json")
    with pytest.raises(ValueError):
        report.load(out, None, "0" * 64)
    pairs, replay = report.load(out, None, receipt)
    assert replay == result and len(pairs) == N
    effects = report.paths.summarize(pairs)
    assert len(effects) == 142 and all(r["ties"] == N for r in effects)
    assert report.crosscheck(effects, result["exact"]) == 1
    # Even an edit to the final blind case must invalidate publication.
    last = out / "controls_blind/case_2000.json"
    last.write_bytes(last.read_bytes() + b" ")
    with pytest.raises(ValueError):
        report.load(out, None, receipt)
