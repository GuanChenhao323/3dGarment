import torch
from draw_typed_construction import TIMING, policy


def test_different_initial_allocations_share_final_instructions():
    z = torch.tensor([[105.0, 100.0], [140.0, 100.0]])
    typed = [["ease", 0, 0.1], ["gather", 0, 1.4]]
    mode = [0, 0]
    b = {"equal": {"rules": mode}, "separate": {"rules": [0, typed[1]]}}
    choices = policy(z, {"typed": typed, "mode": mode}, b)
    assert all(choices[k][1] == typed for k in TIMING)
    assert choices["mode"][1] == mode
    assert torch.allclose(choices["early"][0], z)
    assert torch.allclose(choices["no_ease"][0], choices["separate_start"][0])
    assert torch.allclose(choices["no_ease"][0][0], torch.tensor([102.5, 102.5]))
    assert torch.allclose(choices["equal_start"][0][1], torch.tensor([120.0, 120.0]))
