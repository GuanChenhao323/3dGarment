from tests.test_degree_forest_tables import records


def test_operation_geometry():
    rows = records("operation_contours")
    scores = {(v["group"], v["arm"]): v for v in rows}
    assert len(rows) == len(scores) == 20
    for v in records("boundary_geometry_scores"):
        if v["arm"] == "joint_raw" and (v["group"], "free") in scores:
            x = scores[v["group"], "free"]
            for k in ("n", "valid", "complete", "matched", "over", "iou_ppm", "f1_ppm"):
                assert x[k] == v[k]
            for m in ("iou", "f1"):
                assert x[m + "_ppm_sum"] == v[m + "_sum"]
    for v in rows:
        n = v["n"]
        assert n >= v["valid"] >= v["complete"] >= v["clean"] >= 0
        assert v["valid"] == v["cut_pass"] + v["cut_fail"]
        assert (
            v["panels"]
            >= v["supported"]
            >= v["panels_different"]
            >= v["different"]
            >= 0
        )
        if v["group"] in ("novel", "external_new"):
            assert v["excluded"] >= v["blocked"] >= 0 and n >= v["blocked"]
        else:
            assert v["excluded"] == v["blocked"] == -1
        if v["arm"] == "mode":
            assert v["panels_different"] <= v["label_changes"]
        if v["arm"] == "free":
            assert v["max_um"] == v["changed"] == 0
        if v["arm"] == "operation":
            assert v["different"] == 0
    pairs = records("operation_contour_pairs")
    assert len(pairs) == 96
    for r in pairs:
        a = scores[r["group"], "operation"]
        b = scores[r["group"], r["control"]]
        m = r["metric"]
        key = m + "_sum" if m.endswith("_ppm") else m
        assert r["higher"] + r["lower"] + r["tie"] == a["n"]
        assert r["net"] == a[key] - b[key]
        if m in ("complete", "clean", "cut_pass"):
            assert r["net"] == r["higher"] - r["lower"]
    a, b, i, m, s = [
        scores["all", k] for k in ("operation", "free", "image", "mode", "displaced")
    ]
    x = {
        "over_free": int(a["complete"] - b["complete"] >= 3),
        "over_controls": int(
            a["complete"] > i["complete"]
            and a["complete"] > m["complete"]
            and a["complete"] >= s["complete"]
        ),
        "retain": int(min(a[k] - b[k] for k in ("clean", "cut_pass")) >= -2),
        "fidelity": int(
            a["iou_ppm_sum"] >= b["iou_ppm_sum"] and a["f1_ppm_sum"] >= b["f1_ppm_sum"]
        ),
    }
    assert records("operation_contour_gate") == [{**x, "project": int(all(x.values()))}]
