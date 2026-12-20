"""Select one of four original development plans without evaluation labels."""

from pathlib import Path

import torch
from choice_evidence import MODES, decision, describe
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_edge_budgets import hidden
from fit_shadow_planner import SPEC, parser
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from rank_seam_probability import PLANS
from seam_fragments import signature


@torch.no_grad()
def run(features, data, serial, plain, root, paired, small, first):
    private(root)
    if small:
        raise ValueError("Never transfer small-pilot scores")
    fit = root / "shadow_choice/choice"
    source, idx = inputs(fit, "all", "learn_list_choice")
    if source["spec"] != digest(SPEC) or digest(fit / "fit.json") != idx["fit.json"]:
        raise ValueError("Incorrect weights")
    learned = read(fit / "fit.json")
    if learned["support"]["n"] != 2000 or set(learned["rules"]) != set(MODES):
        raise ValueError("Wrong fit")
    p = root / "edge_budget_plans"
    archive, files = inputs(p, "all", "rank_edge_budgets")
    net, keys, vocab, x, cfg, _ = hidden(features, data, serial, plain, root, "val")
    if not (
        digest(p / "all/done.json") == PLANS
        and cfg["paired"]
        == source["paired"]
        == archive["paired"]
        == digest(paired / "paired.json")
    ):
        raise ValueError("Changed images or assignments")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "plans": PLANS,
        "fit": digest(fit / "all/done.json"),
        "helpers": {
            **archive["helpers"],
            **source["helpers"],
            **signature(
                (
                    "learn_list_choice",
                    "choice_evidence",
                    "fit_edge_budgets",
                    "propose_bundle_graphs",
                    "rank_edge_budgets",
                    "marginal_draw",
                )
            ),
        },
    }
    dec = Search(keys, vocab)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    rows = []
    for i in PILOT if first else range(1, 501):
        cs = checked(p, files, i)["candidates"]
        if len(cs) != 4:
            raise ValueError("Unexpected list width")
        summary = describe(dec, z[i - 1], cs)
        policies = {k: decision(rule, summary) for k, rule in learned["rules"].items()}
        rows.append(
            {"rank": i, "input": files[f"case_{i:03d}.json"], "choices": policies}
        )
    out = root / "shadow_choice/picks"
    seal(out, meta, rows, first)
    print(
        "selection",
        digest(out / ("first" if first else "all") / "done.json"),
        flush=True,
    )


if __name__ == "__main__":
    p = parser()
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
