from tests.test_completed_tables import rows


def test_exact_mesh_replay():
    runs = rows("gain_assembly")
    contact = rows("gain_contacts")
    assert len(runs) == 9 and len(contact) == 12
    lookup = {(r["subset"], r["method"]): r for r in contact}
    assert len(lookup) == 12
    for r in runs:
        c = lookup[r["subset"], r["method"]]
        assert all(
            r[k] == c[k]
            for k in (
                "vertices",
                "strain95_ppm",
                "frames",
                "seam_mean_um",
                "seam_max_um",
                "converged",
            )
        )
        assert r["ran"] == 1 and c["frames"] == 240
        assert r["intersection_end"] == c["f239_raw"]
        assert r["intersection_start"] == c["start_raw"]
        assert r["penetrating"] == c["inside"]
        for k in ("bad", "dxf_bad", "mesh_bad"):
            assert 0 <= r[k] <= r["joins"]
    for r in contact:
        for f in ("start", "f0", "f40", "f60", "f239"):
            assert r[f + "_raw"] >= r[f + "_remote"] >= r[f + "_same"] >= 0
        assert (r["subset"], "reference") in lookup
