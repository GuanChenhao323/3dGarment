# Checks for the four-proposal degree comparison

The [decoder](degree-coverage.md) maximizes a sum of image scores and a bonus for adding previously unseen slot states. This specializes the structured diversity approach of [Prasad, Jegelka and Batra](https://proceedings.neurips.cc/paper_files/paper/2014/hash/8fcd0c8d0e4335895172454b51bcc506-Abstract.html). A candidate has a single local state per named panel. For the currently selected list, the number of new states is therefore a sum of indicators over mask choices. Add their bonuses to the corresponding logits and keep the same linear stitch constraints. Subtracting a constant per group to make its minimum cost zero preserves the optimum because exactly one option is active per group. A repeated graph cannot supply a new degree at an existing slot. We make no approximation guarantee for the constrained list objective.

The verifier independently decodes every token stream. It checks actual addresses, skips previously used graph classes, and recomputes utility on the proposals across all three lists at each selection step. Finding a strictly better available candidate invalidates the run. Passing this check alone cannot certify optimality against proposals outside those lists.

## Interpretation frozen before grading

For each list hit gained over a comparator, test the comparator in order. Does it admit an anonymous assignment of the required degrees, does any of its proposals hit the panel multigraph, and does any hit the signed sewn order? Report the first missing condition. A remaining failure after signed order concerns detail, either free boundary subdivision or instruction recovery according to the metric. Repeat in reverse to account for losses. Missing degree certifies that the old choices alone cannot explain the new hit. An available degree assignment does not establish a feasible rewiring. Union recall is target assisted. The decision rule stays as registered.

## Commands

Use the feature, data, serial and plain-model paths from the [Joint study](sewn-address-development.md), the same private root, training stream, references and CPU environment. Use the first command with `--first` before the full run. Do likewise for grading only after all predictions are sealed. Append `--published` to the generation or grading command to replay the corresponding archive. The final audit supports `--published` once its table is exported.

```sh
python -B experiments/structure/degree_coverage.py "$features" "$data" "$serial" "$plain" "$star" "$paired" predict
python -B experiments/structure/verify_degree_coverage.py "$star"
python -B experiments/structure/degree_coverage.py "$features" "$data" "$serial" "$plain" "$star" "$paired" grade --refs "$refs"
python -B experiments/structure/audit_degree_changes.py "$star" "$refs"
```
