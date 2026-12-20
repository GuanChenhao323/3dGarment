# Local panel coverage and command prediction

A familiar set of panels can form an unfamiliar garment. The [inventory study](panel-inventory.md) tests whether local panel contacts are available in training, whether a planner can choose them from the image, and whether it can give them the right operations. We used the existing 500 development images, including the 111 with unseen signed contours and 42 with unseen panel multigraphs. These sets overlap. A novel multigraph here means absent from the 10,000 training designs. It does not establish novelty relative to an entire procedural library.

![Order recovery and command prediction](../paper/panel_inventory.svg)

## How far do familiar panels go?

We canonicalized 109,440 training panels into 723 local sewn cycles, or 2,272 when the operation and donor are included. Each cycle preserves the order of stitches, internal mates, repeated neighbors and flips. It discards names, unsewn edges, lengths and coordinates. The full-boundary variant keeps unsewn edges.

Among the 828 panels in the 42 new graphs, only four occurrences lacked a sewn cycle in training. The [reference-assisted construction](../reports/inventory_capacity.csv) allows the evaluator to use the target to select panels and connect them. Counts below give designs out of 42. One and two sources respect available copies and allow unused panels.

| Required local information | Identical inventory in training | At most one source | At most two sources | Unlimited reuse |
|---|---:|---:|---:|---:|
| Sewn order | 4 | 11 | 40 | 40 |
| Sewn order, type and donor | 0 | 0 | 27 | 36 |
| Entire boundary | 2 | 6 | 39 | 39 |
| Entire boundary, type and donor | 0 | 0 | 19 | 35 |

The four identical inventories on novel graphs demonstrate that different global bindings can share local counts. Yet [on these 42 images](../reports/inventory_generation.csv) neither 8B model recovered the entire sewn inventory and Typed recovered it on just four. All four also recovered the order. Rewiring while preserving every local token could not fix the failed orders on this subset.

## Can an image choose a better inventory?

We [predicted normalized panel multiplicities](inventory-generation.md) from the frozen image descriptor by ridge regression. For each image the Typed generator supplied a base plan and balanced alternatives, using its original named slots and predicted commands. The anonymous score uses no slot names. We sealed 500 base plans, 19,671 single changes and 6,409 double changes before evaluation. All 500 inputs remain in each row.

| Selection | Sewn order | Full boundary order | All types and donors | All values within 3 mm |
|---|---:|---:|---:|---:|
| Original Typed | 296 | 180 | 199 | 113 |
| Anonymous | 242 | 149 | 168 | 103 |
| Structure alone | 236 | 146 | 165 | 104 |
| Named | 262 | 159 | 176 | 102 |
| Training mean | 51 | 30 | 38 | 16 |
| Shifted image | 50 | 31 | 37 | 22 |
| Reference choice per column | 410 | 257 | 241 | 130 |

Each command column requires a single bijection preserving sewn order and flip for the entire design. The last column also requires all preceding command tests under that bijection. It uses the [independent reference amount criterion](ordered-drawings-results.md). The full boundary column is a separate structural test. None of these counts measures geometric conformity after solving.

The [anonymous selector](../reports/inventory_plans.csv) switched 231 plans, including 31 double edits. It recovered 21 sewing orders while losing 75, a [paired difference](../reports/inventory_pairs.csv) of −54 designs (95% interval −72 to −36). It gained no complete programs and lost ten (−17 to −4). On new graphs it gained two orders and lost all four originals. No variant [passed the advance rule](../reports/inventory_gate.csv).

## Do observed roles rule out the errors?

The 3,944 proposals for new graphs contained a correct sewn order for 16 designs. Using the true structural inventory as the query could select all 16, yet those selections recovered zero complete donor assignments. Across the whole menu, one design had a correct assignment. We [transported reference operations](inventory-role-support.md) through an actual alignment on each of the 16. All 16 could be expressed using observed local roles with reuse. On 12 of the 15 misses, every correctly ordered candidate already used only locally observed roles. A filter rejecting unseen roles would leave these errors in place. [All subsets and controls](../reports/inventory_roles.csv) include a second query that uses the reference roles too.

## Do adjacent stitches help?

We [trained three matched readers](cyclic-messages.md) on 301,662 seams over 10,000 programs for 12 epochs. Graph combines the image with messages along the two panel directions, across the seam and over its panel. Local replaces the message inputs by the endpoint state. Dark trains without an image. Shift gives Graph another image at inference. The original Typed reader is an incumbent with different features and training. Only the new fits share initialization, order and parameterization. The readers predicted operations on all sealed candidates without access to their original commands. The table fixes the original Typed selection on every image.

| Reader | Order | Type | Donor | Through 3 mm |
|---|---:|---:|---:|---:|
| Original | 296 | 212 | 199 | 113 |
| Graph | 296 | 173 | 158 | 102 |
| Local | 296 | 146 | 127 | 81 |
| Dark | 296 | 127 | 118 | 98 |
| Shift | 296 | 58 | 55 | 44 |

Graph gained 39 donor assignments over Local and lost eight, a net 31 (18 to 44). It gained 40 net over Dark (27 to 54), but only four complete programs (−1 to 10). Against Original it gained 12 donor assignments and lost 53. The [paired difference](../reports/cycle_effects.csv) was −41 (−56 to −26). At 3 mm it gained two and lost 13, or −11 (−19 to −4). Intervals use 10,000 paired design resamples with seed 1212. They describe variation across this development set at one training seed.

On new graphs, even [reference selection](../reports/cycle_scores.csv) recovered complete donor assignments for only one design with Graph, one with Original and two with Dark. No reader recovered a full program. We [retain the original reader](../reports/cycle_gate.csv) and stop expanding this search. The current study does not evaluate the reserved T2 comparison.

## Reproduction

Use the restricted server with the archived [ordered predictions](ordered-drawings-results.md#reproduction), [balanced proposal inputs](port-components-results.md#reproduction) and the variable definitions and `twice` function in [gather order](gather-order-results.md#reproduction). Keep the private directories under the account home. Start with a clean output namespace containing the sealed prerequisites for a fresh run. The commands below run the pilot before the full stage.

```bash
paired="$data"
addr="$a"
f="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
args=("$features" "$f/project_6eb8869/full/data" "$f/project_6eb8869/full/fit" "$f/plain_fb1ddfe/full/fit")
twice scripts/panel_inventory.py "$paired" "$star"
twice scripts/grade_panel_inventory.py "$val" "$addr" "$paired" "$refs" "$star"
twice scripts/generate_inventory_plans.py "${args[@]:0:4}" "$paired" "$star"
twice scripts/grade_inventory_plans.py "$paired" "$refs" "$star"
twice scripts/inventory_role_support.py "$paired" "$refs" "$star"
twice scripts/train_cycle_messages.py "${args[0]}" "$paired" "$star"
twice scripts/predict_cycle_messages.py "${args[0]}" "$paired" "$star"
twice scripts/grade_cycle_messages.py "$paired" "$refs" "$star"
```

For the existing installation, use just the preceding variable definitions and the following verification commands. The [daily record](../reports/daily/2026-12-20.md) identifies the archived runs. Individual predictions, matches and training information remain on the server.

```bash
nice -n19 "$py" -B scripts/grade_panel_inventory.py "$val" "$addr" "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/grade_inventory_plans.py "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/inventory_role_support.py "$paired" "$refs" "$star" --published
nice -n19 "$py" -B scripts/grade_cycle_messages.py "$paired" "$refs" "$star" --published
"$py" -B scripts/plot_panel_inventory.py
```
