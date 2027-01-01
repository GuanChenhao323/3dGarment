from tests.test_degree_forest_tables import records


def block(file):
    return {(r["group"], r["family"], r["metric"]): r for r in records(file)}


def test_intact_and_panel_bounds():
    a = block("proposal_intact")
    b = block("proposal_panel_pool")
    assert len(a) == 4 * 2 * 15 and len(b) == 4 * 2 * 5
    for table in (a, b):
        for (group, family, metric), v in table.items():
            if group == "unseen":
                for k, x in v.items():
                    if isinstance(x, int):
                        assert x == sum(
                            table[g, family, metric][k]
                            for g in ("familiar_graph", "novel")
                        )
            if table is a:
                assert v["either"] == v["spatial"] + v["auto"] - v["common"]
            else:
                assert v["pool"] >= v["either"] >= max(v["spatial"], v["auto"])
                assert v["pool"] + v["one"] + v["many"] == v["n"]
                assert v["missing"] >= v["one"] + 2 * v["many"]
    for g in ("all", "unseen", "familiar_graph", "novel"):
        for f in ("learned", "direct"):
            for k in ("spatial", "auto", "either", "pool"):
                vals = [
                    b[g, f, l][k] for l in ("slots", "flip", "kind", "side", "amount")
                ]
                assert vals == sorted(vals, reverse=True)
                if k == "pool":
                    continue
                assert a[g, f, "commands"][k] <= vals[-1]
                assert a[g, f, "oriented"][k] <= vals[1]
                seq = [
                    a[g, f, l][k]
                    for l in (
                        "valid",
                        "both",
                        "incidence",
                        "sewn_order",
                        "oriented",
                        "commands",
                        "together",
                        "optimistic",
                    )
                ]
                assert seq == sorted(seq, reverse=True)
                assert (
                    a[g, f, "together"][k]
                    <= a[g, f, "residual"][k]
                    <= a[g, f, "oriented"][k]
                )


def test_existing_scores():
    a = block("proposal_intact")
    for x in records("two_proposal_union"):
        if (x["family"], x["policy"]) in (
            ("learned", "predicted"),
            ("direct", "lookup"),
        ):
            r = a[x["group"], x["family"], x["metric"]]
            assert (r["spatial"], r["auto"], r["common"], r["either"]) == (
                x["spatial"],
                x["auto"],
                x["both"],
                x["union"],
            )
    for r in records("paired8_signed_residual"):
        if r["subset"] != "signed" or r["arm"] not in (
            "program_emitted",
            "geometry_procedure",
        ):
            continue
        family = "learned" if r["arm"] == "program_emitted" else "direct"
        for k in ("oriented", "residual", "commands", "together", "optimistic"):
            assert r["signed" if k == "oriented" else k] == a["all", family, k]["auto"]
    for g in ("unseen", "all", "novel"):
        r = [x for x in records("height_target_stages") if x["group"] == g]
        assert a[g, "learned", "oriented"]["spatial"] == sum(
            x["n"] for x in r if x["category"] in ("free", "exact")
        )


def test_matches_figure():
    import xml.etree.ElementTree as ET

    from paper.plot_unfamiliar_proposals import ROOT, figure

    image = figure()
    assert image == (ROOT / "unfamiliar_proposals.svg").read_text(encoding="utf8")
    assert len(ET.fromstring(image).findall("{*}rect")) == 21
