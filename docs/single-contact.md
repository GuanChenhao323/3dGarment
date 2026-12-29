# S285. Can changing a single contact or self join recover the contact graph?

Use the same generated drawings and original independent references as S284. This diagnosis is restricted to equal panel counts and incorrect contacts. Preserve all nodes, including those isolated after dropping self joins. Check both the original simple undirected graph with loops and its loopless version. Ignore edge multiplicity. Classify the loopless comparison in this order.

1. Equal under node relabeling.
2. A single missing or extra contact. Remove one edge from the larger edge set and test graph isomorphism.
3. One misplaced endpoint. Delete one edge from each graph, marking one endpoint in each as the same retained panel. Require isomorphism preserving this mark.
4. One replaced pair. Permit both endpoints to change.
5. More changes needed.

Also report whether self joins are necessary for distinguishing the original graphs and whether the full graphs admitting any one contact addition, deletion or replacement already agree on self joins under the same witness. For this last test, allow editing only non-loop edges while preserving every self join. An oracle comparison can refute coverage but cannot demonstrate that images can identify the correct edits.

Replay S284, first eight ranks then the 500. Count correct contacts and wrong panel counts separately. On the 14 remaining contact failures with equal panel counts on novel graphs, prioritize self joins if at least eight have equal loopless graphs. If fewer, prioritize predicting one inter-panel edit when at least eight can be repaired with that edit while preserving loops. Otherwise prioritize joint roster and partner generation. Keep all grades fixed.
