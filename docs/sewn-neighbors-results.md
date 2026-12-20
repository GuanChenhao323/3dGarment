# Predicting adjacent stitch partners on image-generated panels

On the same 500 generated panel graphs, a cyclic neighbor prior raised the number of correct signed orders from **242 to 288**. Complete numerical programs increased from 99 to 111. The result passed the [planned test of the local effect](sewn-neighbors.md). It missed the separate requirement of matching Bundles on both order and complete programs. Bundles recovered 292 orders.

![Correct orders and complete requests with generated or supplied structure](../paper/sewn_neighbors.svg)

## Image-only comparison

The image fixes the set of named panels and stitch counts per pair for the first four rows. We rechecked the old optimum without a neighbor term on every graph. Marginal adds the training frequencies of the selected endpoints. Permuted and Neighbor use the same endpoint histograms, with different successor assignments. The last two rows use other image planners and can change the graph. The 111 unfamiliar discrete contours and 42 unfamiliar graphs are subsets of the development set.

| Decoder | Graph / 500 | Signed order | Discrete contour | Directed roles | Full | Order / 111 | Full / 111 | Order / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Predicted | 297 | 242 | 124 | 162 | 99 | 17 | 4 | 3 | 1 |
| Marginal | 297 | 250 | 124 | 166 | 103 | 18 | 4 | 3 | 1 |
| Permuted | 297 | 231 | 111 | 152 | 93 | 15 | 4 | 2 | 1 |
| Neighbor | 297 | 288 | 163 | 179 | 111 | 27 | 4 | 5 | 1 |
| Bundles | 307 | 292 | 172 | 178 | 109 | 28 | 3 | 5 | 0 |
| Coupled | 321 | 308 | 190 | 204 | 116 | 30 | 4 | 5 | 0 |

Signed order requires a common cyclic correspondence with correct flips on the sewn positions. Discrete contour also checks free positions. Full adds all operation types, donor sides and numerical requests within 3 mm on the reference receivers to signed order. It can pass even when the positions of free edges differ. No variant rejected any design.

Relative to Predicted, Neighbor gained 47 orders and lost one (+9.2 percentage points, 95% interval +6.33 to +12.45). It gained 12 full programs with no losses (+2.4 points, +0.97 to +4.07). Against Marginal it gained 38 orders and lost zero (+7.6 points, +5.06 to +10.61). Against Permuted it gained 57 orders with no losses. We resampled 325 signed-contour groups 10,000 times. These intervals describe this repeatedly studied development cohort. They do not correct for selection across experiments.

Among the 42 unfamiliar graphs the order change versus Predicted was two gains and no losses, with an interval from zero to +11.90 points. Only six of the generated graphs matched, so five correct orders leave one additional order reachable with this input. Just two recovered all directed roles. The only complete program was already correct before applying the prior.

Neighbor changed which positions were sewn in 109 designs and changed partner or flip with unchanged sewn positions in another 71. At fixed named addresses 19,678 of 28,532 reference endpoints matched their partner and flip, up from 19,378. These endpoint counts diagnose errors in the original indexing. The primary order score permits consistent relabeling and cyclic shifts.

[Complete results](../reports/neighbor_scores.csv) · [Paired changes](../reports/neighbor_pairs.csv) · [Endpoint errors](../reports/neighbor_detail.csv) · [Decision](../reports/neighbor_gate.csv)

## Reference-assisted assignment

After sealing the image-only outputs we supplied the correct graph, boundary sizes and sewn positions, following the previous [Mask diagnostic](join-assistance.md). The optimizer could only change partners, flips and serialization. Both the original mask and all three rescored variants used the same image logits. The order comparison can now succeed on all 500 designs in principle, subject to availability of compatible stitches.

| Scoring rule | Order / 500 | Full / 500 | Order / 111 | Full / 111 | Order / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Original mask | 319 | 98 | 30 | 2 | 9 | 1 |
| Marginal | 340 | 105 | 35 | 3 | 11 | 1 |
| Permuted | 317 | 97 | 33 | 3 | 10 | 1 |
| Neighbor | 432 | 122 | 66 | 5 | 21 | 1 |

On unfamiliar graphs Neighbor gained twelve orders with zero losses over the original assignment (+28.57 points, +16.67 to +42.86). The number of designs assigning at least one endpoint to a wrong named panel fell from 33 to 25. The fixed-address definition can disagree with signed matching if two panels serve interchangeable roles. Only three of the 21 ordered designs also recovered all directed operations. Just one passed the numerical test. This diagnostic supports the partner-scoring mechanism and leaves substantial errors in operation selection.

## What the model can change

The original [count predictor](join-counts-results.md) chooses which panels appear and how many stitches connect every pair. We read these decisions from its generated output. We then optimize the panel boundary lengths in edge positions, which positions receive stitches, their partners, flips and serialization. The trained image head supplies its usual type and amount at each chosen stitch. Panel coordinates are outside this experiment.

[AutoSew](https://arxiv.org/html/2602.22052v1) and its [implementation](https://github.com/RenderZone-URJC/AutoSew) address correspondence given panel contours. The paper uses GraphSAGE to aggregate neighboring features and transport with an unmatched assignment. Here adjacency depends on which edges the model chooses to sew. A free edge can separate successive sewn positions. Our optimizer chooses the ordered sequence of partners at the same time as the sewing positions. It uses named address frequencies and is sensitive to indexing. Our [previous transition model](boundary-transitions.md) held the stitching fixed and optimized operation labels.

## Sparse cyclic matching

Each of the 301,662 training stitches contributes its two endpoints. At an endpoint we record the individual stitch identity and which end is on the current panel. Visiting a panel's sewn endpoints in increasing index order and wrapping to the beginning gives 603,324 transitions overall. With one sewn endpoint, the cycle returns to itself. We found 10,815 distinct ordered transitions. Permuting successors within panel name produced 108,689, with both marginal histograms unchanged. This control changes the concentration of the transition table and can introduce impossible adjacencies. The independent frequency baseline is therefore important alongside the permutation control.

Let $p(v)$ be the empirical probability of endpoint $v$ among endpoints on this panel, and $q(v | u)$ the fraction of occurrences of $u$ followed by $v$. The contribution for each successive pair is

$$
\tfrac12 \log(0.1 p(v)+0.9 q(v | u)) =
\tfrac12 \log(0.1 p(v)) +
\tfrac12 \log(1 + 9 q(v | u)/p(v)).
$$

The first term can be included in the individual stitch scores. The second is positive only for observed transitions. The [solver](../experiments/structure/decode_neighbors.py) adds a continuous variable in $[0,1]$ for each possible positive bonus. At each endpoint, the sum of outgoing arc variables and the sum of incoming arc variables are separately bounded by that endpoint's binary selection. At each boundary position, its sewn indicator plus the sum of variables whose open cyclic intervals contain that position is at most one.

For binary stitch decisions, an arc skipping any selected endpoint must have zero weight. Only the next selected endpoint is eligible. All consecutive observed arcs can take weight one together because the interiors of their cyclic intervals are disjoint. Assigning them one is optimal since every bonus is positive. Missing arcs need no variable. This argument also covers wraparound and a single selected endpoint. It explains why integrality is necessary for stitch selection but unnecessary for the additional arc variables.

### Checking the upper bound

The many shuffled transitions make even a small graph expensive. We first solve a relaxation with only some outgoing arcs expanded. For each unexpanded endpoint we pay the largest remaining outgoing bonus whenever the endpoint is selected. This can overestimate the true score. Write the relaxed constraints as $B x \le b$, $E x=e$, and $l \le x \le h$, with objective $c^T x$. For any $\mu \ge 0$ and free $\nu$, write $r=c-B^T\mu-E^T\nu$. An upper bound is

$$
U=\mu^T b+\nu^T e+\sum_i \max(l_i r_i,h_i r_i).
$$

For an active binary candidate with bounds zero and one and a negative residual, forcing it on reduces this bound to $U+r_i$. We independently recompute these quantities and discard only choices unable to match a feasible solution with a numerical margin of 0.0001. A rounded candidate can raise the lower bound only after every original constraint is checked and the score is evaluated on the actual cycles. The remaining integer problem keeps the 2,000-node limit.

We checked the returned objective against direct summation on every successful solve. [Small problems](../tests/test_decode_neighbors.py) cover self joins, singleton cycles and alternative prefixes. A [second enumeration](../tests/test_neighbor_enumeration.py) considers every three-stitch matching on two boundaries of up to five positions. It includes crossed partners, unused positions, variable boundary sizes and three random score vectors. Both screened and unscreened optima were checked against enumeration.

## Cross-check on a different generated graph

Because the correct graph count limited the original comparison, we ran a [post hoc transfer](neighbor-transfer.md) using panel names and stitch counts from Coupled on the same images. Both decoders retained the single-stitch image logits and instruction model. Only the second used the cyclic prior. The graph matched the original input in 348 cases, allowing direct reuse. Every design yielded a valid plan. The combined system uses two different fits, so its comparison against Coupled alone is diagnostic.

| Graph source and method | Graph | Order | Contour | Directed roles | Full | Order / 111 | Full / 111 | Order / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Predicted with Neighbor | 297 | 288 | 163 | 179 | 111 | 27 | 4 | 5 | 1 |
| Coupled as originally generated | 321 | 308 | 190 | 204 | 116 | 30 | 4 | 5 | 0 |
| Coupled graph with single-stitch scores | 321 | 256 | 127 | 170 | 101 | 18 | 2 | 3 | 0 |
| Coupled graph with Neighbor | 321 | 309 | 170 | 188 | 113 | 28 | 2 | 5 | 0 |

Changing the input to Neighbor gained 44 orders and lost 23. Every change came from the 50 newly correct and 26 newly incorrect graphs. Among the 271 inputs where both graphs were correct, signed-order and full-program success never changed. The coincidence of these margins does not imply identical generated plans.

On the Coupled graphs, adding the prior to single-stitch scores gained 54 orders and lost one (+10.6 points, +7.54 to +13.94). Against the original Coupled planner, it gained four orders and lost three (+0.2 points, −0.84 to +1.25). It gained seven full programs and lost ten (−0.6 points, −2.28 to +0.99). The two recovered the same five orders on unfamiliar graphs and neither recovered a full program there. This follow-up also failed its drawing criterion.

[Transfer scores](../reports/transfer_neighbors.csv) · [Paired effects](../reports/transfer_neighbor_pairs.csv) · [Changes of graph](../reports/transfer_neighbor_routes.csv) · [Decision](../reports/transfer_neighbor_gate.csv)

### How did the full programs change?

A [paired audit](neighbor-choices.md) compares original Coupled with Neighbor on Coupled graphs. It matches named endpoint pairs and flips, compensating for reversed storage of a stitch before comparing donor sides. Below, boundary size means the number of discrete edges on each named panel.

| Structure relative to Coupled | Designs | Designs with changed instructions at shared stitches | Full gains | Full losses |
|---|---:|---:|---:|---:|
| Same boundaries and signed stitches | 271 | 100 | 5 | 3 |
| Same signed stitches, different boundary sizes | 61 | 27 | 1 | 0 |
| Different endpoints, partners or flips | 168 | 73 | 1 | 7 |

Among 6,843 shared stitches on identical discrete structures, 224 changed type, 25 changed donor with the same type and 87 changed amount alone. The eight changes of full success in that stratum isolate the instruction readout. In the last row, both structure and commands could change. Seven of ten full losses occurred there. The two subsets of 271 in this section and the previous one were selected by different criteria.

In the original image comparison, introducing Neighbor changed 180 structures and left the instructions on every shared signed stitch unchanged. Of the 105 Neighbor outputs with a new mask or a new local bundle, 31 matched the signed order and ten passed the full command check. None matched the full discrete contour. With Coupled graphs, the analogous 89 outputs gave 42 signed orders, ten full programs and zero complete contours. They contributed one order gain and one loss relative to Coupled. That one gain failed the full command check. These subsets reflect a method's output and are unsuitable for comparing overall rates. [Attribution counts](../reports/neighbor_choices.csv)

## Decision

Retain the cyclic score as a constraint on the selection of partners in future comparisons. It substantially improved both matched single-stitch baselines, including on correctly supplied positions. The observed advantage over the strongest existing generator was too small to warrant a drawing run. New combinations without matching contours provide no evidence of expanded design coverage.

A useful next test is whether the prior systematically replaces rare true boundaries with frequent ones. On fixed image graphs, compare candidates that agree on the signed order and differ in the unsewn boundary. This isolates the lost free edges from errors in which panels meet. Preserve the same operation readout, include failures and compare discrete contour and full commands jointly. A gain in sewing order alone cannot establish improved drawing fidelity. No continuous coordinates, simulation results or reserved E1 outputs enter these comparisons.

## Reproduction

Use the [private six-argument CPU setup](heldout-choice-replay.md#commands-on-the-research-server) with the archived [conditional counts, masks and image scores](join-counts-results.md#reproduction). The input checks pin these study receipts. First train on 128 designs and then on 10,000. The other stages use the original 16-image pilot and 500-image development split. The second generation stage reads a reference-assisted output only after the first generation stage is sealed.

```bash
s=experiments/structure
twice() {
    "${cpu[@]}" "$@" --first
    "${cpu[@]}" "$@"
}
twice "$s/sewn_neighbors.py" "${args[@]}"
twice "$s/execute_neighbors.py" "${args[@]}"
twice "$s/execute_neighbors.py" "${args[@]}" --assisted
twice "$s/evaluate_neighbors.py" "$star" "$paired" "$refs"
twice "$s/transfer_neighbors.py" "${args[@]}"
twice "$s/transfer_neighbors.py" "${args[@]}" --refs "$refs"
twice "$s/audit_neighbor_choices.py" "$star"
python -B -m experiments.structure.plot_neighbors
```

For a published replay use `"${cpu[@]}" "$s/evaluate_neighbors.py" "$star" "$paired" "$refs" --published`. This checks the archived decisions and regenerates the grades and tables. Running the two generation stages again also recomputes the optimizations. All inputs, weights, individual decisions and sample references remain on the server.

| Stage | Revision | Pilot receipt | Full receipt |
|---|---|---|---|
| Training transitions | a0e339c4 | c99c1ff2 | f2f2423e |
| Image graphs | ee784885 | 69c4f785 | d5ab24fe |
| Supplied masks | ee784885 | 32e16027 | e665c8c4 |
| Scores | b8678a85 | c8e9c5f3 | f7fe0b96 |
| Transfer generation | e30286a3 | 86a4949e | 1e8a7282 |
| Transfer scoring | e30286a3 | c84676bd | 210b7224 |
| Attribution | 86e070dd | b6e9ee2d | 6fcb4d55 |
