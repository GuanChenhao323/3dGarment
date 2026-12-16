import numpy as np
import pytest
from decode_jacket_headers import MODES, Counts, panel_cases
from stitch_prefix import MATCH


class Alphabet:
    eos_token_id = 127
    all_special_ids = (127,)

    def __len__(self):
        return 129

    def get_vocab(self):
        return {self.decode([i]): i for i in range(128)} | {',"': 128}

    def decode(self, ids, **kwargs):
        return "".join(',"' if i == 128 else chr(i) for i in ids)

    def encode(self, s, **kwargs):
        return [128] if s == ',"' else [ord(c) for c in s]


@pytest.mark.parametrize(
    "mode,expected", list(zip(MODES, [(2, 2), (3, 2), (3, 4)], strict=True))
)
def test_only_requested_fields_change(mode, expected):
    tok = Alphabet()
    g = Counts(tok, "geometry", 1, mode)
    s = '{"meta":{"units":"mm","n_panels":2,"n_stitches":2,"compact_mirror":0},"panels":['
    logits = np.zeros(129)
    logits[ord("2")] = 1.0
    result = tok.decode(
        [g.choose(0, ord(c) if c != "@" else 128, logits) for c in s.replace(',"', "@")]
    )
    assert tuple(map(int, MATCH["head"].fullmatch(result).groups())) == expected
    assert g.audit[0]["panels"]["rank"] == 2
    assert result == s.replace('panels":2', f'panels":{expected[0]}').replace(
        'stitches":2', f'stitches":{expected[1]}'
    )


def test_jacket_roster_excludes_outputs():
    src = {"cases": [{"rank": i} for i in range(1, 113)]}
    assert len(panel_cases(src)) == 16
    src["cases"].pop(2)
    with pytest.raises(ValueError):
        panel_cases(src)


def test_order_and_panel_adjacency_are_distinct():
    from grade_jacket_headers import adjacency, sewn
    from measure_external_fronts import key

    def example(order, scale=1):
        sizes = {"back": 4 * scale, "a": 2, "b": 2}
        return sizes, [
            (("back", scale * j), (name, n), 0) for j, (name, n) in enumerate(order)
        ]

    same = [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
    adjacent = example(same)
    split = example(same, 2)
    alternate = example([same[0], same[2], same[1], same[3]])
    assert adjacency(adjacent) and adjacency(alternate)
    assert key(adjacent) != key(split)
    assert sewn(split) == sewn(adjacent) != sewn(alternate)
    assert not adjacency((adjacent[0], adjacent[1][1:]))
    assert not adjacency((adjacent[0], [(("a", 0), ("a", 1), 0)] * 2 + adjacent[1][2:]))
