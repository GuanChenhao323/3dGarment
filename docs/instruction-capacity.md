# How much can a stitch address tell us?

We separate two questions. Even if we knew the answers for the whole development set, how many designs could a deterministic table recover simultaneously? When we fit a table using only the training split, how well does it actually work on a drawing?

![A synthetic ratio example and exact design-level limits](../paper/instruction_capacity.svg)

## A ceiling for complete sets of instructions

The [earlier ambiguity study](assignment-intent.md) counted errors per opening using the true donor length. Here each of the 500 reference patterns earns one success only when **every** instruction is recovered. We use the [independent receiver test](rule-recovery.md). A prediction must have the right type and, where applicable, the right donor. A gather proposal $p$ for a declared ratio $t$ and reference receiver length $R$ must satisfy $R |p-t|/t \leq 3$ mm. For ease, replace the denominator by $1+t$ and compare the upper limits of the two intervals. Thus acceptable numerical answers lie in the closed interval

$$
[t - 3(t+c)/R,\; t + 3(t+c)/R],
$$

where $c=0$ for gathers and $c=1$ for ease. Intersect with $[1.1,\infty)$ or $[0,0.5]$, respectively. Equality needs no number. The receiver length determines the test and is hidden from the table. We use rational arithmetic for the interval endpoints after reading the stored floating point values.

### Conflict graph

Fix what the table can see. Each design is one vertex. Join two vertices if any shared key requires incompatible types or sides, or disjoint acceptable numerical intervals. A key occurs at most once per design.

**Claim.** The largest number of simultaneously recoverable designs equals the independence number of this graph.

**Proof.** A common table cannot satisfy both ends of any conflict. Conversely, in an independent set, every occurrence of one key agrees on the discrete instruction. Its closed intervals overlap pairwise. The largest lower endpoint is at most the smallest upper endpoint, so a common numerical answer exists. Choose one such value independently for each key. This constructs a table satisfying every instruction on the selected designs. The proof concerns recovery of requests. It does not establish geometric feasibility after projecting connected panels.

Our [first check](../scripts/bound_whole_instructions.py) constructs a feasible set and partitions the vertices into conflict cliques. At most one design per clique can pass. These bounds agree except for the local address, where they give 257 to 260. The [exact search](../scripts/certify_instruction_capacity.py) splits disconnected components, removes closed clique neighborhoods and branches on including or excluding a vertex. If the neighbors of a vertex form a clique, one can take the vertex and remove its entire closed neighborhood. A maximum independent set omitting it can exchange its one selected neighbor for it. A separate set-based verifier replays the branching proof, checks the selected set and verifies every interval intersection. Small graphs are compared against enumeration.

### What each key reveals

* **Local address** includes named endpoints, edge indices, flip, panel sizes and the cyclic binary sewn/free word rooted at each endpoint. Sorting endpoints canonicalizes the donor. This contains enough information to implement all fallbacks of the trained controls below.
* **Full topology** uses the ordered list of panel names and edge counts, every ordered stitch with flip, and the queried stitch index. It keeps the original enumeration and cyclic starts. This is more information than a multigraph, or a graph canonicalized up to renaming.
* **Roles** adds the correct types and sides for the whole design. It leaves numerical values unknown.
* In the last two interventions we supply either the ease values or the gather values. We remove those tests without revealing the supplied numbers to the other decisions. Both start from Roles.

| Available information | Conflicting design pairs | Designs touching a conflict | Maximum correct / 500 | Minimum lost |
| --- | ---: | ---: | ---: | ---: |
| Local address | 3,919 | 343 | 257 | 243 |
| Full topology | 163 | 101 | 441 | 59 |
| Roles | 44 | 43 | 476 | 24 |
| Roles with ease supplied | 38 | 37 | 479 | 21 |
| Roles with gathers supplied | 6 | 6 | 497 | 3 |

[Constructive bounds](../reports/whole_instruction_bounds.csv) and [exact capacities](../reports/whole_instruction_capacity.csv) use 14,266 requirements. All proof objects, key witnesses and ranks stay on the research server. The search allows choosing a table after reading all reference answers. These are finite-sample limits for the specified inputs only. A model that additionally observes images, coordinates, continuous design parameters or other context can distinguish designs that share these keys. An imperfect generator can also encode information in a changed topology. The limits do not apply directly to generated outputs.

## Training a matched pair of tables

We [fit two tables](../scripts/fit_stitch_address_table.py) on the same 301,662 stitches from 10,000 training patterns. Both vote among equality, ease with either donor and gathering with either donor. We sort endpoints before voting. Ties prefer equality, then ease, then gathers, then the first canonical donor within the role. For the winning role we take the median log ratio (log of one plus the cap for ease) and invert the transformation. Length uses the [existing inference rule](../scripts/prepare_anonymous.py) on training curves. A difference up to 1 mm gives equality. Otherwise a long-to-short ratio below 1.1 gives ease and larger ratios give gathering. Procedure uses the program declarations. Both use identical lookup keys at inference.

First try both named edge addresses with flip and both panel sizes. Then drop both sizes. Next try the sorted pair of rooted occupancy words, flip and a self-seam flag. The anonymous fallback cannot direct an asymmetric operation if its two words coincide, so ties at this level and absent keys use equality. The three training inventories have 7,046, 2,318 and 8,037 keys, respectively. The lookup uses no drawing coordinates or generated rule values. The names and stitch addresses still carry information about the source drafting program.

We [store solved drawings](../scripts/project_stitch_addresses.py) before [independent grading](../scripts/grade_stitch_addresses.py). All policies reuse the same input within an arm, a fresh 10 mm per-vertex L1 movement budget and the frozen local solver. We replay the primary equality scores and emitted scores on generated inputs. Rejections, solver failures and no-match designs remain in all design totals. Verified requires T2, complete initial matching, valid cuts, directed error within 3 mm and stable, passing rematching. Full checks every reference instruction. Own checks every proposed operation on the solved drawing within 3 mm. Joint is the intersection of Verified, Full and Own. This last condition is stricter than the two-way intersection reported in [the original amount analysis](paired-amounts.md).

### First frozen 8B outputs

The [full development replay](paired8-results.md) includes these eight images. On identical Program drawings, emitted instructions verify 76 designs and Procedure verifies 73, with five gains and two losses.

On the [first eight paired images](../reports/address_generated_first.csv), each model had two generation rejections and one complete initial correspondence. The program model also produced one drawing with no match. On program drawings, emitted instructions recovered 84 reference requests within tolerance, Procedure 86 and Length 82, among 258 reference requests with 101 initial matches. On geometry drawings, Procedure recovered 88 and Length 85, with 104 matches. No method verified a design. The [paired table](../reports/address_generated_first_pairs.csv) checks the reader and does not estimate a generalization advantage. These eight belong to the 500 development inputs. The primary comparison for the full replay is emitted instructions against Procedure on the same program drawing.

### Calibration with every reference panel and stitch provided

The [supplied-target calibration](../reports/address_targets.csv) uses 500 complete drawings and 14,266 seams. Here the row called Emitted is the original label supplied with the drawing. It gives the exact declaration and cannot serve as a prediction. Both trained lookups had 14,245 size-specific matches, 17 matches after dropping size, one anonymous fallback and three defaults.

| Rule source | Correct requests | Full | T2 | Verified | Own | Joint | IoU | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equality | 10,585 | 67 | 174 | 156 | 171 | 59 | .981445 | .980779 |
| Length | 10,291 | 73 | 141 | 127 | 193 | 65 | .984215 | .979328 |
| Procedure | 11,036 | 129 | 172 | 155 | 186 | 108 | .984345 | .979319 |
| Supplied label | 14,266 | 500 | 448 | 377 | 462 | 377 | .997189 | .994500 |

Procedure versus Length gained 58 designs and lost two on Full, gained 28 and lost none on Verified, and gained 45 and lost two on Joint. The [paired bootstrap](../reports/address_target_pairs.csv) over 10,000 design resamples gave +5.6 percentage points for verification (95% interval +3.8 to +7.6) and +8.6 for Joint (+6.2 to +11.2). Own fell by seven. The higher T2 of equality compared with Procedure shows why the simpler control remains important. Accuracy of the declaration, compliance with one's own instructions and independent verification are distinct outcomes.

We also [fixed every successful design](../scripts/locate_address_losses.py) of each table and removed its incompatible neighbors before repeating the maximum independent set search. This preserves complete instruction recovery on those designs, without fixing the exact numerical predictions. Procedure had 129 complete hits. At most 128 additional designs could be satisfied without losing one of them, reaching the unrestricted local maximum of 257. This is an existence result using all answers. It does not provide an image-only way to identify or learn those corrections. [Preservation counts](../reports/address_preserve.csv).

### Equality replay and numerical sensitivity

An initial equality-only diagnostic followed the written endpoint order. The frozen primary evaluator sorts the two endpoints within each equality request. We [reconciled](../scripts/reconcile_stitch_addresses.py) all 500 projections under the primary convention, checking that every other policy retained exactly its original instructions and resulting coordinates. The two equality conventions describe the same constraint algebraically. Yet 19 designs had some coordinate difference and two exceeded 1e-8 mm. On one design, changing coordinates by about 1.4e-14 mm changed stitch F1 from 1 to 0.8846. On another the largest absolute coordinate change was 1.19 mm. The canonical equality results above supersede the written-order diagnostic. The two learned tables and the supplied program retain the emitted-program convention. The first eight generated score and contrast files were byte-identical under both replays.

## Reproduction

Use the [paired validation setup](paired-validation.md) for `PY`, `Large`, `Validation` and `REF`. Use a fresh server home subdirectory for the study. The first generated pass reads only the sealed first eight. The second requires the two complete 500-image archives. The [queue script](../scripts/run_stitch_addresses.sh) can serialize this second pass after the existing instruction checks. The projection manifests include one additional source hash file alongside the eight or 500 design files.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$PWD/scripts:${PYTHONPATH:-}"
D="$Large/paired"
W="$HOME/sim_outputs/address_study"
run_address() { nice -n19 "$PY" -B -u "scripts/$1.py" "${@:2}"; }
for mode in --first ""; do
    run_address fit_stitch_address_table "$D" "$W/fit" $mode
    run_address bound_whole_instructions "$D" "$REF" "$W/bounds" $mode
    run_address certify_instruction_capacity "$D" "$REF" "$W/bounds" "$W/exact" $mode
done
for mode in --first ""; do
    run_address project_stitch_addresses "$D" "$W/fit" "$W/target" $mode
    run_address grade_stitch_addresses "$D" "$REF" "$W/target" "$W/calibration" $mode
    run_address locate_address_losses "$D" "$REF" "$W/calibration" "$W/exact" "$W/preserve" $mode
done
for mode in --first ""; do
    run_address project_stitch_addresses "$D" "$W/fit" "$W/generated" --validation "$Validation" $mode
    run_address grade_stitch_addresses "$D" "$REF" "$W/generated" "$W/paired" --validation "$Validation" $mode
done
"$PY" -B scripts/plot_instruction_capacity.py
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{bound_whole_instructions,whole_instruction_tables,instruction_capacity,stitch_address_table,stitch_address_scores}.py
```
