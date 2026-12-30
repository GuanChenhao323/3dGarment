# S388. Which legal rivals can observed layouts expose?

Run only after [S387](observed-graph-loss.md) seals the independent plans and grades. Use the same 42 unfamiliar multigraphs and their nested 14 new external adjacencies. No generation with reference information. No E1 access. Compare Joint with Observed. Reuse the target-restricted S386 Joint solution after checking its objective, reconstruct Observed's under identical restrictions, and keep failures in the counts.

For the same image scores let W be the best unconstrained legal layout score, T the best under the target named graph, and B the highest scoring of the 4,392 distinct training layouts. All use summed structural logits after marginalizing instructions. B measures the hardest single seen competitor, even though S387 averages exponentiated scores within each graph. Verify W is at least B and T. For every autonomous anonymous graph error report whether its exact layout appeared in training, whether only its named graph appeared, or neither did. Check that no target named graph is among the 2,357 training graphs. Distinguish three cases with tolerance 0.0001 nats.

1. Even a seen rival outscores T.
2. Only a new combination decisively outscores T. Here W > T + tolerance and B ≤ T + tolerance.
3. No decisive deficit relative to T. A tie need not be solved by reranking.

Report the winner's signed order and full program along with the target-restricted outcomes. Check the first eight unfamiliar cases before the full pass. References are for diagnosis only. If at least one third of graph errors in both arms have only a new decisive rival, investigate using unobserved legal changes during training. Otherwise first examine what the image scores prefer among observed alternatives, before paying for online search. This criterion addresses the existence of competing decisions. It cannot isolate what supervision will fix them.

[Learning to rank feasible solutions](https://proceedings.mlr.press/v162/mandi22a.html) and [comparing adjacent solutions](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e7dd11514cc84c83622e4f5766f9eafa-Abstract-Conference.html) motivate separating the offered alternatives from the prediction objective. Here supervision supplies a documented layout and its program. We lack a ground-truth cost vector and make no claim of enumerating adjacent vertices.
