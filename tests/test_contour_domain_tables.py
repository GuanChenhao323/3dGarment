"""Compare aggregate domains, nonlinear probes and independent source counts."""

import pytest

from tests.test_contact_guidance_tables import index


@pytest.mark.parametrize("suffix", ["first", "image"])
def test_contour_counts(suffix):
    counts = index("contour_domains_" + suffix, "support", "arm")
    follow = index("contour_replay_" + suffix, "support", "arm", "method")
    pilot = index("exhausted_prefix_first", "support", "arm", "method")
    images = index("role_amount_scores", "support", "method")
    assert len(counts) == (4 if suffix == "first" else 3)
    assert len(follow) == 3 * len(counts)
    for (tag, arm), r in counts.items():
        if suffix == "first":
            a, _, m = arm.partition("_")
            prev = pilot[tag, a, m or "original"]
            assert r["target"] == prev["n_gt"] and r["links"] == prev["n_pred"]
        else:
            prev = images[tag, arm]
        for k in ("n", "valid", "matched", "complete"):
            assert r[k] == prev[k]
        assert (
            r["valid"]
            == r["capacity"] + r["insufficient_panels"] + r["insufficient_edges"]
        )
        assert (
            r["complete"]
            <= r["addressable"]
            <= r["mapped"]
            <= r["capacity"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["address_pass"] <= r["addressable"]
        assert (
            r["matched_blocked"]
            <= r["available_blocked"]
            <= r["available"]
            <= r["target"]
        )
        assert r["matched"] <= min(r["links"], r["available"])
        for k in ("any", "cycle", "fixed"):
            assert (
                sum(r[k + "_" + s] for s in ("excluded", "assigned", "unknown"))
                == r["capacity"]
            )
        assert r["changed_panel_only"] <= min(r["cycle_assigned"], r["fixed_excluded"])
        assert r["order_blocked"] <= min(r["any_assigned"], r["cycle_excluded"])
        assert r["fixed_assigned"] <= r["mapped"]
        for m, key in [
            ("geometry_map", "address_pass"),
            ("cycle", "cycle_assigned"),
            ("fixed", "fixed_assigned"),
        ]:
            v = follow[tag, arm, m]
            assert v["n"] == r["n"]
            assert (
                v["eligible"]
                == r[key]
                == v["joint_excluded"] + v["witness"] + v["unknown"]
            )
            assert v["added_clean"] <= v["clean"] <= min(v["cut"], v["directed"])
            assert v["cut"] <= v["witness"]
            assert v["directed"] <= v["rematched"] <= v["witness"]
            assert v["same_requests"] <= v["rematched"]
            assert v["clean"] - v["added_clean"] <= r["complete"]
    if suffix == "image":
        for table in (counts, follow):
            for (tag, *others), r in table.items():
                if tag != "all":
                    continue
                for k, v in r.items():
                    if isinstance(v, int):
                        assert v == sum(
                            table[(t, *others)][k] for t in ("seen", "unseen")
                        )


def test_capacity_coverage():
    beam = index("beam_contour_capacity", "support", "method")
    contact = index("guided_contact_plans", "support", "method")
    domain = index("contour_domains_image", "support", "arm")
    assert len(beam) == 18
    for (t, m), r in beam.items():
        a = beam[t, "original"]
        assert a["slots"] == domain[t, "learned"]["capacity"]
        for pre in ("", "beam_"):
            assert (
                r[pre + "graph"]
                <= r[pre + "degrees"]
                <= r[pre + "slots"]
                <= r[pre + "panels"]
                <= r["drawn"]
            )
            assert r[pre + "sizes"] <= r[pre + "slots"]
        for k in ("panels", "slots", "degrees", "graph"):
            assert r["beam_" + k] == a[k] + r["new_" + k] - r["lost_" + k]
            assert r[k] <= r["beam_" + k] <= beam[t, "all_beams"]["beam_" + k]
        assert r["new_slots"] == sum(
            r["rescue_" + x] for x in ("empty", "short_edges", "short_panels")
        )
        if m in ("original", "guided", "shift", "seams"):
            for k in ("drawn", "graph", "beam_graph"):
                assert r[k] == contact[t, m][k]
        if t == "all":
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == beam["seen", m][k] + beam["unseen", m][k]
