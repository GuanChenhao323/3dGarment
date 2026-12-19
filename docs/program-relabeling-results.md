# When moving the vertices cannot recover the intended program

[Protocol](program-relabeling.md) · [Exact minima](../reports/leaf_counts.csv) · [Paired outcomes](../reports/leaf_pairs.csv) · [Geometric cross-check](../reports/relabel_cross.csv) · [Four-plan study](four-free-plans-results.md)

A solver can adjust the geometry until a wrong instruction happens to produce acceptable lengths. It cannot turn an equality into a declaration of permitted ease. We ask whether a **fixed** proposed program could recover every reference operation even if we could choose its correspondence freely. We measure recovery with the reference receiver, not with the lengths on the deformed pattern. This is a necessary condition for joint success. It places no such restriction on passing a purely geometric assessment.

## Why the bound holds

Every complete match induces a bijection between the panels participating in stitches, because panel matching is one-to-one and every stitch at both ends must be covered. We remove isolated panels, keep self-stitches and multiplicities, and consider all isomorphisms of the remaining panel multigraphs. For a given panel map, we assign parallel stitches within each panel pair by minimum cost. For a self-stitch, the map does not force an end to be the donor, so either ordering is allowed. No two stitches share a sewing edge. This makes the assignments independent across panel pairs. We minimize the number of mismatches separately for type, then type with direction, then both with the numerical requirement. Each zero is an existence result under unrestricted edge rearrangement.

A geometric evaluator must choose one of these assignments to recover the complete program. Ignoring edge order, panel shape and admissible movement can only make that task easier. A positive minimum therefore certifies at least that many incorrect requests for any geometric assignment covering the same stitches. Conversely a zero can be unattainable in actual geometry. We count each alternative independently and use the best result per design when reporting the four-plan bound.

### Repeated panels

The original enumeration stopped at 20,000 maps on seven proposals for four images. We kept [unresolved outcomes](../reports/relabel_counts.csv) in a conservative upper bound. The [exact calculation](../scripts/resolve_program_symmetry.py) strips a panel if it has just one distinct neighbor other than itself, has no self-stitch and its neighbor has at least two distinct adjacency entries. It keeps the two ends of an isolated two-panel component. Each retained panel carries the number of removed neighbors for each stitch multiplicity. These profiles must agree across a core isomorphism. Within each profile class every assignment of removed panels extends the core map. Its cost matrix contains the optimal stitch assignment for each possible pair of removed panels. A second linear assignment thus gives the exact cost of extending the map. We replayed the extended maps on the original graphs. The results agreed with every previously resolved minimum. No proposal remained unresolved.

## Results on the 500 development images

| Fixed instructions | First plan possible | Any of four possible | Any of four on 111 unseen contours | Any of four on 42 novel multigraphs |
|---|---:|---:|---:|---:|
| Equal | 52 | 56 | 5 | 1 |
| Measured lookup | 66 | 69 | 0 | 0 |
| Procedure lookup | 109 | 115 | 6 | 0 |
| Separate | 73 | 76 | 4 | 0 |

The lookup uses predicted panel names. Separate uses anonymous proposals and cannot issue ease. These are different information sets and vocabularies. On the first plan Procedure and Separate both passed the relaxation on 65 designs. Procedure alone passed on 44 and Separate alone on eight. [Paired transitions](../reports/leaf_pairs.csv) concern the relaxation, without any redrawing.

For Separate with all four plans, 103 designs had no candidate with the right stitch count, 22 more had no compatible active graph, 230 failed on operation type, four on direction and 65 on amount. The remaining 76 included 65 with actual full program recovery and 63 joint successes. **On the 111 unseen contours, all four possible joint successes were already achieved by the first plan.** On 42 novel panel multigraphs only 14 had a compatible active graph. Thirteen of those 14 failed on type and the last on amount. With these commands fixed, neither increasing the projection budget nor improving the panel match can yield another unseen joint success. This conclusion is specific to these four lists and this reader.

## Completeness of stitches and completeness of panels

The registered stitch criterion permits unmatched isolated panels. Among 2,000 proposals on 500 designs, 122 proposals succeeded jointly. Only 62 of those also recovered the entire panel multigraph. In the other 60 the stitched subgraphs were isomorphic, but panel counts differed. With stitched nodes already paired, the discrepancy is exactly a difference in isolated-panel count. This analysis does not determine whether those panels were functionally necessary.

Many proposals pass on the same design. Across distinct designs, requiring the correct panel multigraph alongside joint success reduces the four-plan ceiling from 63 to 62. Requiring the full signed contour reduces it to 47. First-plan counts are 60, 60 and 46 respectively. We retain the registered endpoints and report these stricter conjunctions separately.

## How much of the lookup gain comes from ease?

[Intervention](relabel-ease.md) · [Counts](../reports/easebound_counts.csv) · [Gains and losses](../reports/easebound_pairs.csv)

On the first plan, turning Procedure's ease commands into equality lowered the ceiling from 109 to 69, below Separate's 73. The change lost 42 designs and gained two. Copying only Procedure ease commands to Separate at predicted equalities raised its ceiling from 73 to 111. It gained 41 on 239 targets with ease and lost three on 261 without. The same change on four plans raised the ceiling from 76 to 117. Thus the original difference cannot be attributed to superior prediction under a common vocabulary. The intervention also imports named panel information. It does not measure an execution gain.

## Does the limitation persist for trained ease readers?

We applied the same bound to [all eight earlier readers](../reports/readerbound_scores.csv) on the original first drawing per design. These are their own archived instructions. The earlier anonymous Lookup policy and AddEase above use different sources of ease. Their counts need not coincide. The actual outcomes are from the [fixed-coordinate study](joint-ease-results.md).

| First-plan reader | Relaxation permits | Also fully matched | Program recovered | Joint | Unseen possible / joint |
|---|---:|---:|---:|---:|---:|
| Separate | 73 | 61 | 61 | 60 | 4 / 4 |
| Lookup | 108 | 88 | 88 | 85 | 4 / 4 |
| Categorical | 118 | 95 | 94 | 91 | 7 / 7 |
| Interval | 117 | 94 | 94 | 91 | 7 / 7 |
| Histogram-matched length control | 85 | 66 | 66 | 65 | 0 / 0 |

Interval has 26 designs between its bound and actual joint success. Of these, 23 have incomplete geometric correspondence and the other three recovered the program but failed the remaining checks. This is conditional headroom, not an estimate of what a drawing model can achieve. For each of Categorical and Interval, all seven possible successes on unseen contours were already recovered. Of the other 104, 68 had a stitch-count mismatch, six were incompatible after removing isolated panels, 25 failed at type, one at direction and four at amount. None of the eight readers could recover a full program on any of the 42 novel multigraphs with the original proposals. This diagnostic on the strongest readers uses rank one only. The four-proposal result concerns Separate.

**Decision.** Stop optimizing coordinates alone for unseen joint success with these fixed predictions. Future experiments need to change the predicted stitch graph or the operation, with controls that can issue the same types. Count graphs with all panels alongside stitch-level completeness. Keep the independent evaluation unchanged.

## Reproduction and ties

Use the private inputs and sealed outputs from the [four-plan study](four-free-plans-results.md#reproduction), with the existing [Joint ease predictions](joint-ease-results.md#scope-and-reproduction). Execute under the same single-thread CPU setup. For a fresh archive keep a fixed hash seed across pilot and full runs.

```bash
export PYTHONHASHSEED=0
for name in program_relabeling resolve_program_symmetry relabel_ease bound_joint_ease; do
  for flag in --first ""; do
    nice -n19 "$py" -B "scripts/$name.py" "$root" "$paired" "$refs" ${flag}
  done
done
for flag in --first ""; do
  nice -n19 "$py" -B scripts/check_program_relabeling.py "$root" ${flag}
done
for seed in 0 1212; do
  PYTHONHASHSEED="$seed" nice -n19 "$py" -B scripts/verify_program_maps.py "$root" "$paired" "$refs"
done
nice -n19 "$py" -B scripts/check_program_relabeling.py "$root" --published
nice -n19 "$py" -B scripts/bound_joint_ease.py "$root" "$paired" "$refs" --published
```

The original byte-level replay of the exact search stopped when a different optimal map was returned. That check requires identical witness identities, which can vary with enumeration order. Use [the tie-aware verifier](../scripts/verify_program_maps.py) for the three assignment archives. It checks every saved panel bijection, recomputes each cost on the full multigraph, finds the minimum again with the exact solver and regenerates the six published tables. The two runs checked 33,288 witnesses each, with 969 and 1,197 different optimal maps respectively. Every minimum and all six tables agreed. The geometric cross-check and earlier reader bound contain no witness identities.

Original pilot/full receipts start with `ce0ab7cd` / `1d2ac592` for capped enumeration, `ec7fe7f3` / `165dce53` for the exact algorithm, `81557bd2` / `30a0226d` for the cross-check, `7b32544c` / `cff52220` for the ease ablation and `0042ad68` / `0fdbffe6` for the original readers.
