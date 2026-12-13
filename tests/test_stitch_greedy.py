import pytest
import torch
from stitch_greedy import Greedy

from sewable.gen.stitch_program import compact
from tests.test_stitch_prefix import sample


class Tokens:
    eos_token_id = 0
    all_special_ids = (0,)
    pieces = ("<end>", "?", "{", '"meta":', compact(sample()))

    def __len__(self):
        return len(self.pieces)

    def get_vocab(self):
        return {s: i for i, s in enumerate(self.pieces)}

    def decode(self, seq, **kwargs):
        return self.pieces[seq[0]]


def test_fallback_greedy_and_batch_independence():
    decoder = Greedy(Tokens(), "program", 2)
    a = torch.tensor([[4.0, 9.0, 1.0, 7.0, 5.0], [8.0, 6.0, 4.0, 3.0, 1.0]])
    scores = decoder(torch.zeros((2, 5)), a)
    assert scores.argmax(1).tolist() == [4, 2]
    b = torch.tensor([[1.0, 9.0, 8.0, 7.0, 5.0], [3.0, 6.0, 4.0, 2.0, 8.0]])
    assert decoder(torch.zeros((2, 6)), b).argmax(1).tolist() == [0, 3]
    stats = decoder.diagnostics([compact(sample()), '{"meta":'])
    assert stats[0]["complete"] and not stats[1]["complete"]
    assert stats[1]["changes"] == {"head": 2}
    with pytest.raises(ValueError):
        decoder(torch.zeros((2, 9)), a)
    with pytest.raises(ValueError):
        decoder.diagnostics(["", ""])


def test_no_valid_token_counts_as_failure():
    decoder = Greedy(Tokens(), "geometry", 1)
    x = torch.tensor([[1.0, 7.0, -float("inf"), 5.0, 4.0]])
    assert decoder(torch.zeros((1, 1)), x).argmax(1).item() == 0
    assert decoder.diagnostics([""])[0]["dead_end"]
