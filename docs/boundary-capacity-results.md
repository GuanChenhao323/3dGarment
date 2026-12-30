# S312–313. What a new pairing cannot fix

[Search comparison](edit-margin-results.md) · [Count protocol](stitch-range.md) · [Range table](../reports/stitch_range.csv) · [Capacity protocol](boundary-capacity.md) · [Bound table](../reports/boundary_capacity.csv)

Allow a reference to choose from all seven S304 plans and both S305 four-plan lists. They share the first proposal, leaving at most 13 distinct options per design. The pool contains fixed-role planner outputs only. The 8B generators are outside this test.

On the 42 unfamiliar panel graphs, the pool offered the correct stitch count on 19 designs, up from 16 across the seven planners. Of the other 23, every proposal had too few stitches on nine designs and too many on five. On nine more, proposals lay on both sides of the target without hitting it. The closest proposal missed by one on eight designs, by two on five and by at least three on ten. Ten designs had a single proposal with the correct number of panels and enough free edges in total to supply missing stitches. No one direction covered a majority.

## A bound independent of the stitching algorithm

For a proposed drawing let c be the sorted sequence of edge counts per panel. Let d be the sorted sequence of target degrees, counting self stitches twice. First require equal numbers of panels. Under arbitrary panel renaming, the minimum number of additional edge slots needed for the target graph is

$$
B = \sum_i \max(0,d_i-c_i).
$$

For two increasing demands, the extra cost of assigning the larger demand decreases weakly as capacity grows. Switching an inverted pair to sorted order therefore cannot increase cost. Repeating gives the minimum. If B is zero, assign one distinct boundary edge to each incident half of a target stitch and connect the two halves of each stitch. This realizes the target multigraph under unrestricted rewiring. This construction ignores lengths, geometry, roles, visible style, existing pairings and learned command support. A positive B rules out that graph even under those favorable assumptions.

| Pool with no correct stitch total | Designs | Correct panel count | Enough edges in total | Enough on each panel | Exact multiset of panel edge counts |
|---|---:|---:|---:|---:|---:|
| Development |64|43|41|28|1|
| Unfamiliar contours |40|24|22|13|0|
| Unfamiliar graphs |23|16|15|9|0|

The rows are nested. Each column asks whether one proposal meets all requirements through that stage. In the final row seven designs lacked a proposal with the right number of panels. One more lacked enough edges overall. Six had enough edges but could not allocate them to the right panels. Of the seven with the right panel count but positive minimum deficit, two needed one more edge and five needed two or more. Their minimum deficits summed to 30. The other nine passed the relaxed graph test, but none of the 23 matched the full reference edge counts per panel. Only four of the ten possible additions survived per-panel capacity on the same plan, even when allowed to replace old links.

## Decision

Changing only the pairings fails on at least 14 of these 23 designs. Changing the panel inventory and the way boundaries are divided into edges is the next priority. This is a bound on these archived proposals for one target per image. A different construction might express the same visible garment. No reference-selected result is an autonomous hit or evidence about the reserved test.

## Reproduction

Use the environment and sealed [S305–306 archives](edit-margin-replay.md), including S304 plans. Run the stages in order. For established receipts use only the full published invocations. Each measurement rechecks all 500 ordered records, including failed count predictions.

```bash
for study in stitch_range boundary_capacity; do
  args=("experiments.structure.$study" "$star" "$paired" "$refs")
  "${cpu[@]}" -m "${args[@]}"
  "${cpu[@]}" -m "${args[@]}" --published
  "${cpu[@]}" -m "${args[@]}" --full
  "${cpu[@]}" -m "${args[@]}" --full --published
done
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_stitch_range*.py tests/test_boundary_capacity*.py
```

S312 pilot `da22080b6b97`, full `100a09d2bdf862cd6720d551f4bb7fc128a893141bc0362aa36ff030cffff58e`. S313 pilot `7290091c7794`, full `eba6d6bd7318c7fd3ae3075e1fa22b3c835e08f0640fd4ed6eac5c7e97c390e8`. Tests enumerate four-panel permutations, check a counterexample to total capacity and verify that evidence belongs to the same candidate.
