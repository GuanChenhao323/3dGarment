"""Make a post-hoc replacement decision using the two generated incident graphs alone."""

import argparse
import json
from pathlib import Path

import networkx as nx
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_contact_swap import PRED
from paired_program_peers import archive
from plan_contact_swap import POLICIES
from predict_stitch_program import digest
from seam_fragments import signature
from select_by_draft import predictions

PLAN = Path("docs/contact-graph-change.md")
GATES = ("keep", "always", "contacts", "count", "sizes", "graph")


def graph(stitches):
    result = nx.MultiGraph()
    result.add_edges_from((a[0], b[0]) for a, b, _ in stitches)
    return result


def changes(host, edit):
    a = graph(host)
    b = graph(edit)
    count = len(host) != len(edit)
    sizes = count or len(a) != len(b)
    return {
        "count": count,
        "sizes": sizes,
        "graph": sizes or not nx.is_isomorphic(a, b),
    }


def decision(text, proposal):
    result = {}
    for mode in POLICIES:
        key = proposal["choices"][mode]
        if key == "host":
            result[mode] = dict.fromkeys(GATES, False)
        else:
            r = proposal["edits"][key]
            result[mode] = {
                "keep": False,
                "always": True,
                "contacts": bool(r["changes"]),
                **changes(
                    json.loads(text)["stitches"], json.loads(r["text"])["stitches"]
                ),
            }
    return result


def run(val, root, first):
    src = root / "contact_swap"
    meta, ff = inputs(src, "all", "plan_contact_swap")
    info, texts = predictions(val)
    if digest(src / "all/done.json") != PRED or info["split"] != "val":
        raise ValueError("Changed source")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "input": PRED,
        "networkx": nx.__version__,
        "helpers": {
            **meta["helpers"],
            **signature(("plan_contact_swap", "execute_contact_swap")),
        },
    }

    def evaluate(i, name):
        rec = checked(src, ff, i)
        return {
            "input": ff[name],
            "gates": decision(texts["program"][i - 1], rec["hosts"]["program"]),
        }

    rows = archive(root / "contact_gate", stamp, first, evaluate)
    for m in POLICIES:
        print(m, {k: sum(r["gates"][m][k] for r in rows) for k in GATES})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
