"""Check separation of reader inputs, projection reuse and instruction routing."""

import pytest

from experiments.structure import draw_draft_feedback as draw


def test_no_count_or_target_in_feedback(monkeypatch):
    sig = {k: str(i) for i, k in enumerate(draw.commands.INPUTS)}
    h = [["h"]]
    f = [["f"]]
    plan = {"stitches": [1], "operations": h}
    orig = {"rules": {"image": h}, "solutions": {"image": "solver"}}
    monkeypatch.setattr(
        draw.timing, "inputs", lambda items, s: (plan, plan, orig, None)
    )
    readers = {"height": h, "fused_graph": f, "fused_proxy": h}
    trial = {"input": dict(sig), "commands": readers}
    items = [{}, {"input": "origin", "rules": {"aligned": "forbidden"}}, {}, {}, trial]
    seen = []

    def mock(ctx, layer, i, args, bindings):
        seen.append(args[1])
        return {"changed": 1}

    monkeypatch.setattr(draw.timing, "generate", mock)
    result = draw.generate(None, None, 1, items, sig)["feedback"]
    assert seen == [{"input": "origin", "rules": {"aligned": f}}]
    assert result["proxy"]["h"]["solutions"] == {"a": "solver", "h": "solver"}
    assert items[1]["rules"]["aligned"] == "forbidden"
    readers["fused_proxy"] = f
    assert draw.generate(None, None, 1, items, sig)["feedback"]["proxy"]["changed"]
    assert len(seen) == 2
    readers["fused_graph"] = []
    with pytest.raises(ValueError, match="Missing requests"):
        draw.adapt(items, sig, "graph")
    trial["input"] = {}
    with pytest.raises(ValueError, match="Reader source"):
        draw.adapt(items, sig, "proxy")
