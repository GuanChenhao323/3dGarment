import numpy as np
import pytest

from experiments.structure.predict_panel_tail import base, dec, verify_base


def test_historical_replay_uses_same_scores_and_checks_operands():
    keys = [("a",), ("a", "a")]
    vocab = [[(), (1, 1, 0)], [(), ((0, 1, 0),)]]
    bank = [[], [], [], [([0], [0.0], 4), ([3], [0.25], 2)]]
    raw = np.array([0.0, 2.0, 0.0, 1.0, 4.0])
    merged = np.array([0.0, 2.0, 0.0, np.logaddexp(1.0, 4.0)])
    search = dec.Search(keys, vocab)
    plans = base.predict(
        0,
        {"test": (raw[None, :], merged[None, :])},
        dec.Decoder(keys, vocab),
        search,
        bank,
    )
    v = plans["test"]
    assert verify_base(search, bank, raw, merged, v) == 0
    with pytest.raises(ValueError):
        verify_base(search, bank, raw, merged, {**v, "operations": [0]})
