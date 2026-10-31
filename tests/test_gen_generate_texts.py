"""generate_texts: left padding during generation, KV cache forced on, batch_size honoured, padding side restored."""
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - torch is only on the server
    torch = None


class _Tok:
    def __init__(self):
        self.padding_side = "right"


class _Proc:
    def __init__(self):
        self.tokenizer = _Tok()
        self.sides = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "p"

    def __call__(self, text, return_tensors, padding, images=None):
        self.sides.append(self.tokenizer.padding_side)
        ids = torch.zeros((len(text), 3), dtype=torch.long)

        class _B(dict):
            def to(self, device):
                return self
        return _B(input_ids=ids)

    def batch_decode(self, new, skip_special_tokens=True):
        return ["x"] * new.shape[0]


class _Model:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def eval(self):
        return self

    def generate(self, input_ids, **kw):
        self.calls.append((input_ids.shape[0], kw))
        return torch.zeros((input_ids.shape[0], 5), dtype=torch.long)


@unittest.skipIf(torch is None, "torch not installed")
class GenerateTextsTest(unittest.TestCase):
    def test_cache_padding_batches(self):
        from sewable.gen.train import generate_texts
        recs = [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}] * 5
        proc, model = _Proc(), _Model()
        outs = generate_texts(model, proc, recs, 16, batch_size=2)
        self.assertEqual(outs, ["x"] * 5)
        self.assertEqual([b for b, _ in model.calls], [2, 2, 1])
        self.assertTrue(all(kw["use_cache"] for _, kw in model.calls))
        self.assertEqual(set(proc.sides), {"left"})
        self.assertEqual(proc.tokenizer.padding_side, "right")


if __name__ == "__main__":
    unittest.main()
