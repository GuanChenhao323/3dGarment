# Can one training garment supply the missing choices?

The [paired image follow-up](matched-switches-results.md) asks whether both endpoints can be observed on the same remaining structure.

[Protocol](option-sources.md) · [Component counts](../reports/sourcebound_blocks.csv) · [Source counts](../reports/sourcebound_counts.csv) · [Paired support](../reports/sourcebound_pairs.csv) · [Decision](../reports/sourcebound_gate.csv)

The original image model produced four legal sewing structures. For 32 of the 42 new panel graphs, even a reference-assisted combination of their local choices could not recover the correct signed sewing order. We asked two questions. How many of the [missing choices](option-distance-results.md) have to change together? Can the generator borrow all these decisions from one training design?

## Joint changes for a fixed solution

Take a minimum-distance reference solution and one proposed plan. A group can use its choice from either endpoint. If an edge changes from free to sewn, both its panel mask and one bundle change at that address. If ownership moves between bundles, one releases the address and the other consumes it. Every changed equation links exactly two groups with opposite changes. Their binary switches must agree. Connected components therefore give all independent switches under the address equations in this restricted space.

We tried all four starting plans and retained the one with the fewest components carrying missing choices. We checked the action and stitch-count limits for every mixture by summing the negative and positive changes separately for each limit. All mixtures passed these two global checks. The recorded assemblies can have other equally good assignments. The counts below describe the stored minimum-distance solutions.

| Missing orders | One component with missing choices | Two | Three or more | Missing choices coupled to another missing choice |
|---|---:|---:|---:|---:|
| All 136 | 80 | 38 | 18 | 1,612 / 1,660 |
| Unseen contours 69 | 36 | 21 | 12 | 931 / 962 |
| New graphs 32 | 15 | 12 | 5 | 517 / 526 |
| New graphs missing at least six choices, 25 | 9 | 11 | 5 | 501 / 506 |

For the 32 new graph misses there were 57 components carrying missing choices, plus one component comprising only available choices. Of the 57, 34 had at least one training example with the required replacement option for **every** group in the component. Fourteen designs had such support for all their outside components, allowing different examples per component. These statements concern edits between two fixed plans. They cannot lower-bound the number of semantic decisions a designer must make.

## Minimum number of additional sources with free correspondence

Each source offers one option at each group, including absence. Add one binary variable per training design to the earlier assignment formulation. For every unavailable option, require the indicator that it gets selected to be at most the sum of selected sources offering it. The indicator of absence is one minus the sum of active alternatives for that group. Minimize the total number of selected sources. Sources with identical support on the relevant options are interchangeable. The solver may use separate parts of one source without using the whole garment. It may also change the entire panel assignment, free subdivisions and boundary origins.

We recompiled each positive witness, checked all borrowed decisions, rejected redundant sources, and compared the integer optimum to its dual bound. Synthetic tests exhausted all subsets of small source banks. The visual pools use the [archived neighbors](port-components.md), with the wrong image offset by 250 positions. No new distance-normalized proposals entered this study.

| Eligible designs | Training pool | One source | Two | Three or more | Still unavailable |
|---|---|---:|---:|---:|---:|
| All 136 | 10,000 | 116 | 17 | 3 | 0 |
| | Nearest 64 | 85 | 22 | 3 | 26 |
| | Shifted 64 | 17 | 5 | 0 | 114 |
| Unseen 69 | 10,000 | 49 | 17 | 3 | 0 |
| | Nearest 64 | 28 | 18 | 2 | 21 |
| | Shifted 64 | 6 | 2 | 0 | 61 |
| New graphs 32 | 10,000 | 19 | 10 | 3 | 0 |
| | Nearest 64 | 9 | 10 | 1 | 12 |
| | Shifted 64 | 1 | 1 | 0 | 30 |

The original pool already permitted 363 of 500 orders, 41 of 111 unseen contours and ten of 42 new graphs. One design outside the dictionary is in both the full and unseen sets. On new graphs, allowing one nearest source increased the ceiling to 19 of 42. Allowing any number of the 64 increased it to 30. Of the nine recoverable misses with one nearest source, eight were unavailable with the shifted set. None went the other way. This met the criterion for [a blind selector](borrow-options.md). The extra source can contribute to a new combination even though no single training graph equals the new target.

## One prediction without the answer

[Protocol](borrow-options.md) · [Counts](../reports/borrow_counts.csv) · [Paired comparisons](../reports/borrow_pairs.csv) · [Missing orders](../reports/borrow_missing.csv) · [Decision](../reports/borrow_gate.csv)

We kept all free choices from the original four plans. At most one of 64 neighbors could contribute additional choices under One. For an integral decision, one unit of source mass can satisfy every selected outside option only if every source carrying positive mass supplies **all** of them. We checked the intersection explicitly. We optimized the sum across groups of the mean of the image softmax and neighbor frequency. A training vote supplied the same instruction on the same generated address for every method.

| Method | Graph / 500 | Ordered / 500 | Full / 500 | Ordered / 111 | Ordered / 42 | New-order recoveries / 32 |
|---|---:|---:|---:|---:|---:|---:|
| Joint, original first | 316 | 301 | 100 | 29 | 4 | 0 |
| Closed, free choices only | 310 | 299 | 97 | 25 | 4 | 0 |
| Visual, image score only | 307 | 296 | 101 | 27 | 5 | 0 |
| One, single extra source | 304 | 295 | 102 | 23 | 4 | 0 |
| Many, unrestricted sources | 303 | 295 | 102 | 23 | 4 | 0 |
| Shift, wrong image for retrieval | 225 | 220 | 89 | 5 | 1 | 0 |

All methods returned a legal plan on all 500. One used outside choices on 87 designs and recovered only two of the 85 additional attainable signed orders. Against Joint it gained 14 orders and lost 20 (−1.2 percentage points, 95% image interval −3.4 to +1.0). It gained six full programs and lost four (+0.4 points, 95% contour-group interval −0.84 to +1.63). One and Many passed the same sets of orders and full programs, even though Many selected combinations that required multiple sources on 15 designs. Only two of the nine newly reachable new-graph designs used outside choices under One. None got both panel and stitch counts correct. This rules out advancing to drawing under the registered criterion.

## A failure that better source selection alone cannot fix

[Diagnostic](borrow-obstruction.md) · [Score bounds](../reports/borrowbound_counts.csv) · [Solver](../scripts/check_borrow_obstruction.py)

![Reference support and score exclusions on training-unseen panel graphs](../paper/option_sources.svg)

Keep the image score and the frequencies over the 64 candidates fixed. Even if an expert chooses a particular source, all plans made from the four original sets remain available. We maximized the score of a correctly ordered plan, allowing the evaluator to choose the best single source and panel correspondence together. A value strictly below the score of Closed certifies a failure for every source choice.

For a stronger test, fix an available rival $r$. For group $g$ and option $v$, let $q_g(v)$ and $f_g(v)$ be the two marginal scores. Give the correct candidate the advantage

$$
a_g(v;r)=\max\{q_g(v)-q_g(r_g),\ f_g(v)-f_g(r_g)\}.
$$

This upper-bounds its advantage for every convex combination at that group, even if the mixing weight depends on both the image and the group. With the rival fixed, maximize the sum of these bounds across all admissible correct plans. We tested each of the four originals and Closed. If even one rival beats this maximum, every mixture fails. We added 0.00001 to the integer solver's upper bound before requiring a remaining gap greater than 0.0001. Every optimum was recompiled and verified. The synthetic check enumerated both assignments and endpoint choices for every group.

| Excluded from winning | All 85 | Unseen 28 | New 9 |
|---|---:|---:|---:|
| Equal mixture of the two scores | 81 | 27 | 9 |
| Image softmax alone | 84 | 28 | 9 |
| Neighbor frequencies alone | 62 | 24 | 8 |
| Any group-specific convex mixture | 54 | 18 | 5 |

The smallest certified gap for the fixed mean on the nine new cases was at least 0.053666 summed agreement units. Five remained strictly excluded even after granting a separate weight at each group. The remaining four are unresolved. The result depends on the free alternatives remaining eligible and on the two fixed marginal scores. It leaves open scoring a coordinated change directly, using different observations, or predicting constraints that couple the groups. It cannot establish the relative performance of learned and retrieved commands on generated geometry.

## Reproduction

Use the private paths and single-thread CPU environment from [the original length study](length-before-links-results.md), with frozen neighbors from [the component study](port-components-results.md), the original four lists and the [option-distance witnesses](option-distance-results.md). Run the pilot and full evaluations on the server. Source indices and witnesses remain private.

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_option_sources.py tests/test_borrow_options.py
"${cpu[@]}" scripts/audit_option_sources.py "${d[1]}" "$paired" "$star" "$refs"
"${cpu[@]}" scripts/predict_borrow_options.py "${d[@]}" "$paired" "$star" "$fit"
twice scripts/grade_borrow_options.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/check_borrow_obstruction.py "${d[@]}" "$paired" "$star" "$refs"
"${cpu[@]}" scripts/plot_option_sources.py
```

The first two studies include pilots internally. The obstruction diagnostic first tests two eligible cases. Add `--published` to the two audit commands and the grader individually to verify all records and tables.
