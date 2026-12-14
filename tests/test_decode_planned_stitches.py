import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
from anonymous_pattern import START, context, decode_rule
from decode_planned_stitches import predict
from train_panel_counts import extract
from train_planned_stitches import Planned, aligned, assignment


@torch.no_grad()
def test_autoregressive_replay():
    torch.manual_seed(1212)
    net = Planned(9).eval()
    x = torch.randn(3, 9)
    plans = [[(1, 1, 1)], [(2, 1, 2), (0, 1, 3)], [(0, 0, 4), (2, 0, 1), (1, 3, 0)]]
    out = predict(net, x, plans, True)
    for i, (record, p) in enumerate(zip(out, plans, strict=True)):
        t = record["actions"]
        assert extract(t) == p
        states = torch.tensor(context(t))[:, :3]
        _, h, _ = net.step(
            net.image(x[i : i + 1]),
            torch.tensor([[START] + t[:-1]]),
            states[None],
            torch.tensor(aligned(t))[None],
        )
        left, right = zip(*assignment(t), strict=True)
        golden = net.rules(h[0, list(left)], h[0, list(right)]).tolist()
        for a, b in zip(record["rules"], map(decode_rule, golden), strict=True):
            if not a:
                assert b == 0
            else:
                assert a[:2] == b[:2]
                assert a[2] == pytest.approx(b[2], abs=1e-5)
    plain = predict(net, x, plans, False)
    assert plain == [{"actions": z["actions"]} for z in out]
