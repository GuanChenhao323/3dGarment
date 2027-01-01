import torch

from experiments.structure.incident_free import predict, reader


def test_direct_reader_does_not_use_emitted_relations_or_coordinates():
    obj = {
        "panels": [{"name": p, "edges": [{}, {}, {}]} for p in ("p0", "p1")],
        "stitches": [[["p0", 0], ["p1", 1], 0]],
    }
    readers = {"pair": (reader.model.Reader().eval(), torch.zeros(50), torch.ones(50))}
    a = predict(obj, readers)
    obj["panels"][0]["verts"] = [[-1000, 50]] * 3
    obj["relations"] = [["gather", 1, 2.5]]
    assert predict(obj, readers) == a and len(a["pair"]) == 1
