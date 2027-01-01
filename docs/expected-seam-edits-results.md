# S448. Fewer local edits can coexist with fewer correct sewing graphs

[Protocol](expected-seam-edits.md) · [Counts](../reports/seam_edits_scores.csv) · [Paired differences](../reports/seam_edits_pairs.csv) · [Layout changes](../reports/seam_edits_split.csv) · [Gate](../reports/seam_edits_gate.csv) · [Count control](expected-seam-count-results.md)

Keep Height. The directed edit objective produced 204 fewer edits across 500 designs, but recovered 56 fewer multigraphs. In particular, the predicted graph was correct on only two of the 42 unfamiliar graphs, down from eight. The solver returned a legal plan for every arm on every image.

## What the generator optimizes

The four arms reuse a frozen [Height image model](height-routing-results.md) and the same legal layouts. Each panel slot offers a list of boundary masks including absence. Each panel pair offers alternative bundles of seams including no connection. Each nonempty bundle has one or more instruction lists from training. The solver enforces that every occupied boundary position has exactly one stitch partner. All decisions are blind to the target. This study measures generated sewing plans before vertex prediction, cutting or simulation.

**Height** maximizes the sum of local log probabilities after summing over instruction lists. **Edge** instead minimizes expected edits to boundary indices and stitched address pairs including flip. For each chosen structure both use the most probable instruction list. **Late** keeps Edge's exact layout but selects an instruction list by expected edits to individual directed seams. **Joint** uses the latter criterion to select both the layout and its commands. In these tables Joint names a decoding policy. It does not denote the downstream Joint verification test.

Normalize the network's scores over the refined options of each slot, including the empty choice. For a possible item $u$, let $p_u$ be the total probability of options containing that item. If $C$ is the chosen set and $Y$ a random set from that slot,

$$
\mathbb{E}|C\triangle Y| = \sum_u p_u - \sum_{u\in C}(2p_u-1).
$$

This identity needs no independence within an option. Summing over slots gives a surrogate for legal designs because the local distributions can disagree at shared endpoints. We compare sets of boundary indices and sets of stitched pairs. An unsewn edge contributes only its boundary index. In the directed version a stitch specifies the operation and, for ease and gather, the donor. Two gather amount classes merge when comparing roles. The actual numerical value still comes from a selected training refinement. The discrete utility does not reward exact numerical agreement. For a fixed local structure, each refinement has the same constraints. We first maximize its utility over refinements and then solve the original integer program. A small common preference for structural probability breaks near ties as specified in the protocol.

A missing seam costs one edit. At the same address an incorrect flip or role costs two, a deletion and an insertion. Boundary indices and seam addresses use training slot names. The structure checks separately allow panel renaming. Neither the masked slots nor the bundle vocabulary support unrestricted invention of panels and connections.

## Local and whole-design outcomes

| Group | Policy | Predicted seams | Directed seam edits | Boundary + directed edits | Multigraph | Signed order | Exact boundary | Named program |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All 500 | Height | 14,004 | 9,190 | 12,346 | 331 | 323 | 195 | 77 |
| | Edge | 13,725 | 9,099 | 12,226 | 283 | 273 | 169 | 77 |
| | Late | 13,725 | 9,099 | 12,226 | 283 | 273 | 169 | 77 |
| | Joint | 13,677 | 9,019 | 12,142 | 275 | 267 | 168 | 78 |
| Unfamiliar contours, 111 | Height | 4,531 | 3,833 | 5,202 | 38 | 32 | 9 | 4 |
| | Late | 4,403 | 3,821 | 5,123 | 21 | 16 | 3 | 3 |
| | Joint | 4,387 | 3,819 | 5,115 | 20 | 15 | 3 | 3 |
| Unfamiliar graphs, 42 | Height | 2,107 | 1,677 | 2,262 | 8 | 6 | 4 | 0 |
| | Late | 2,030 | 1,636 | 2,220 | 2 | 2 | 1 | 0 |
| | Joint | 2,023 | 1,645 | 2,221 | 2 | 2 | 1 | 0 |

The reference contains 14,266 stitches. Counting correct directed addresses including flip, Height has 9,540 true positives, 4,464 false positives and 4,726 misses. Joint has 9,462 true positives, 4,215 false positives and 4,804 misses. Thus 249 fewer false positives more than offset 78 extra misses in the edit total. The 171 fewer seam edits and 33 fewer boundary edits sum to the 204 difference. Under 10,000 paired resamples of 325 reference contour groups, the change in mean total edits was −0.408 per design (95% interval −1.171 to +0.314). This does not establish improved local accuracy.

The graph loss was measurable. Joint gained four graphs and lost 60 against Height (−11.2 percentage points, 95% interval −14.86 to −7.95). The panel and stitch totals were both right on 283 images versus 340. Among the 26 unfamiliar designs where seven earlier planners missed the stitch count, none of these four policies got that count right. The one extra named program relative to Height came from three gains and two losses. This endpoint checks the type, donor and value at named addresses with a 3 mm tolerance. It does not check the resulting coordinates.

Edge to Late changed two lists without changing a complete named outcome. Changing Late to Joint altered 50 layouts. Joint gained one multigraph and lost nine, with an overall change of −1.6 points (95% interval −2.98 to −0.40). It gained one signed order and lost seven. On the 42 unfamiliar graphs it retained precisely the same two correct multigraphs as Late. This isolates the incremental effect of the roles at layout selection. Most of the difference against Height already appears when changing the structural score alone.

## How role uncertainty changes the layout

Let $E(x)$ be Edge utility on layout $x$ and $J(x)$ the best directed utility at the same layout. Every directed item is a subset of its address event. Their utility difference is therefore

$$
D(x)=E(x)-J(x)=2\sum_{s\in x}\big[p(s)-p(s,r_s)\big]\geq0,
$$

where $r_s$ comes from the chosen instruction list. The common boundary and tie terms cancel. If $x_E$ and $x_J$ maximize the two utilities, then

$$
J(x_J)-J(x_E)=D(x_E)-D(x_J)-[E(x_E)-E(x_J)].
$$

Changing layout can win by choosing a partner with a less ambiguous role or by omitting an uncertain stitch. For example a connection with probability .90 but only .50 for the selected role has Edge utility .80 and directed utility zero. An alternative with probabilities .80 and .70 has utilities .60 and .40. The latter is preferable under the directed criterion even though its address is less likely. A high predicted utility need not mean the reference agrees.

## Reproduction

Use the [S428 environment](band-degree-totals-results.md#reproduction) with the same inputs array and private archive. Call each run_stage without flags, with --published, with --full and finally with --full --published. The last scoring check also needs the CSV tables in reports. Only aggregate results leave the server. The two explanatory runs use the same inputs and verify the published totals.

```bash
run_stage() {
  for flags in "" "--published" "--full" "--full --published"; do
    python -B -m "$@" $flags || return 1
  done
}
run_stage experiments.structure.expected_seam_edits "${inputs[@]}"
run_stage experiments.structure.grade_expected_seam_edits "$ROOT" "$PAIRED" "$REFS" "$DRAW"
run_stage experiments.structure.expected_seam_count "${inputs[@]}"
run_stage experiments.structure.grade_expected_seam_count "$ROOT" "$PAIRED" "$REFS" "$FIXED" "$GRADE"
python -B -m experiments.structure.explain_expected_seam_edits "${inputs[@]}" "$GRADE"
python -B -m experiments.structure.explain_expected_seam_edits "${inputs[@]}" "$GRADE" --full --published
python -B paper/plot_seam_edits.py
```

Protocol revisions 8a6605d1 and c7b1d324. The explanation uses 9f999661. Source order and flip share a two-bit field. All 2,318 training addresses with flip have only one source order each. The replay checks this property before interpreting the grouping. The synthetic test reverses source order and donor independently to check the grade.

| Stage | Revision | Full receipt SHA-256 |
|---|---|---|
| DRAW | 820da65d | `7f88206ffa76d6eab44dd0ffac12177b6ba4d5c1e4d6d0f53b2b226c4ef26fc2` |
| GRADE | 039e93bb | `d33f139583372025ea1616155a7b7f0019d66ad6d625c31c1df33cb1bdcecd63` |
| FIXED | 470de6da | `373708abb3696e1e993fd33cfbb2ae1d11fa3085afa12e0e1c4b7765ae3e86e6` |
| Count grade | a200f6b3 | `470c16f692719b79bd03e11cdf79461af4a3e88d49462719cb20a481e9ee8560` |

Run `python -B -m pytest -q -p no:cacheprovider tests/test_expected_seam_edits.py tests/test_grade_expected_seam_edits.py tests/test_explain_expected_seam_edits.py tests/test_expected_seam_count.py tests/test_seam_edits_tables.py tests/test_seam_count_tables.py` in the server environment. The archive holds each input rank, generated plan, paired grades and parent receipts.
