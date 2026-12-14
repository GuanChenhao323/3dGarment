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

On the [first eight paired images](../reports/address_generated_first.csv), each model had two generation rejections and one complete initial correspondence. The program model also produced one drawing with no match. On program drawings, emitted instructions recovered 84 reference requests within tolerance, Procedure 86 and Length 82, among 258 reference requests with 101 initial matches. On geometry drawings, Procedure recovered 88 and Length 85, with 104 matches. No method verified a design. The [paired table](../reports/address_generated_first_pairs.csv) checks the reader and does not estimate a generalization advantage. These eight belong to the 500 development inputs. The primary comparison for the full replay is emitted instructions against Procedure on the same program drawing.
