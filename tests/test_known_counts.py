import numpy as np
from plan_caption_blocks import sparse
from plan_known_counts import PANEL, SEAM, Constrained
from probe_design_cues import WIDTH, counts


def test_force_a_bundle_and_keep_both_masks():
    model = Constrained(
        {
            ("left_ftorso",): [(), (1, 1, 0), (1, 1, 1)],
            ("skirt_front",): [(), (1, 0, 0)],
            ("left_ftorso", "left_ftorso"): [(), ((0, 1, 0),)],
            ("left_ftorso", "skirt_front"): [(), ((2, 0, 1),)],
        }
    )
    obj = model.costs(np.array([0, 1, 0, 1, 0, 0, 1, 1, 0]))
    truth = [0] * WIDTH
    truth[0] = truth[1] = truth[3] = truth[20] = truth[23] = 1
    for ids in ((3,), PANEL, SEAM):
        result = model.fixed(obj, ids, truth)
        assert counts(sparse(model.table, result)) == truth
        assert result["fine"] == 3
    truth[3] = 0
    assert model.fixed(obj, (3, 20), truth) == {"failure": "infeasible"}
    # The other requested joins can still be cut when the skirt is absent.
    assert model.fixed(obj, (3,), truth)["fine"] == 0
