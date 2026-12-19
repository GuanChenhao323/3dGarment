from tests.test_plan_evidence_tables import read


def test_operation_witnesses():
    for r in read("opdistance_scores"):
        assert r["n"] == 42
        assert r["order"] >= r["feasible"] >= r["zero"]
        assert r["feasible"] == sum(
            r[k] for k in ("zero", "one", "two", "three", "four_plus")
        )
        assert r["feasible"] == sum(
            r[k] for k in ("role_zero", "role_one", "role_many")
        )
        assert r["edits"] == r["kind"] + r["direction"] + r["amount"]
        assert r["edits"] >= r["role_edits"]
    for r in read("opalias_scores"):
        assert r["cases"] >= r["labels"] >= r["hits"]
        assert r["n"] >= r["covered"] >= r["clean"]


def test_conserved_hits_and_ceiling():
    base = {(r["support"], r["plan"], r["reader"]): r for r in read("tiebundle_scores")}
    cap = {(r["support"], r["plan"]): r for r in read("tiecap_scores")}
    assert len(cap) == 27
    for key, r in cap.items():
        assert r["before"] == base[(*key, "independent")]["three"]
        assert r["after"] == base[(*key, "tied")]["three"]
        assert (
            r["before"] - r["after"] == r["base"] - r["tied"] == r["loss"] - r["gain"]
        )
        assert r["loss"] >= r["forced"] == r["base"] - r["retain"] >= 0
        assert r["n"] - r["preservable"] <= r["changed"] <= r["loss"]
        assert (
            r["found"]
            >= r["free"]
            >= r["mask"]
            >= r["state"]
            >= r["shared"]
            >= r["scalar"]
            >= r["tied"]
        )
        assert r["complete"] >= r["possible"] >= r["tied_all"]


def test_blind_readers_and_deltas():
    base = {(r["support"], r["plan"], r["reader"]): r for r in read("tiebundle_scores")}
    cap = {(r["support"], r["plan"]): r for r in read("tiecap_scores")}
    links = {(r["support"], r["plan"]): r for r in read("jointocc_links")}
    scores = read("jointocc_scores")
    assert len(scores) == 189
    for r in scores:
        key = r["support"], r["plan"]
        reader = r["reader"]
        if reader in ("independent", "tied"):
            assert all(r[k] == v for k, v in base[(*key, reader)].items())
        if reader != "independent":
            assert r["whole"] <= cap[key]["possible"]
        assert r["three"] - cap[key]["after"] == r["gain"] - r["loss"]
        assert r["changed"] <= links[key]["groups"] == cap[key]["groups"]
        assert links[key]["complete"] == cap[key]["complete"]
    for r in read("jointocc_effects"):
        assert r["net"] == r["gain"] - r["loss"]
        if r["control"] != "original":

            def total(reader, r=r):
                return sum(
                    z[r["metric"]]
                    for z in scores
                    if z["support"] == r["support"]
                    and z["plan"].startswith(r["arm"] + "_")
                    and z["reader"] == reader
                )

            assert r["net"] == total("joint") - total(r["control"])
