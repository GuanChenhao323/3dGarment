# Where the first plan misses a quantity

[Protocol](novel-counts.md) · [Counts](../reports/novel_counts.csv) · [Paired results](../reports/novel_counts_pairs.csv)

All 500 first-plan grades agreed at graph, signed sewing order and discrete contour resolution. Replaying the three streams against each of 42 reference designs recovered the archived structural grades. The first plan missed at least one total on 34 designs. Two further designs had the right totals but wrong graph. Six had the right graph.

| First plan | N | Original four | Other pool up to 32 | Both | Either | True totals | True degree histogram |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wrong totals | 34 | 8 | 12 | 6 | 14 | 11 | 28 |
| Right totals, wrong graph | 2 | 0 | 2 | 0 | 2 | 0 | 2 |
| Correct graph | 6 | 6 | 3 | 3 | 6 | 6 | 6 |
| All novel graphs | 42 | 14 | 17 | 9 | 22 | 17 | 36 |

Entries count reference multigraph hits. The two banks use different generators and budgets. A reference choosing between them could cover at most 22. All 20 outside that union occur in the wrong-total group and have a feasible graph using the local recombination vocabulary. The privileged histogram reaches 14 of these 20. The other generator's full boundary vocabulary supports 38 of 42 discrete targets, a different feasibility test.

Every wrong-total case incurs a positive observed image cost increase when both totals are enforced. Of 25 graph errors remaining under correct totals, all 25 incur another increase when the degree histogram is supplied. The histogram fixes 19. For each of these pairs the two competing plans have the same totals, so a score correction depending only on those totals preserves the observed ordering. This concerns a fixed score, not a bound on retraining.

On the 34 quantity misses the original four have four signed order hits. The histogram has 16, retaining all four. Only five of the 16 also recover the discrete contour. Freeze further reranking of these two banks alone and [test coordinate transfer](novel-count-drawings.md). These are development diagnostics, with no new autonomous results.

Archive at 9732a32f. First eight fdf534ee6404d36a908d08ee061d8f2813011583d131bf9501f257b70f92d031. Full 3caa104fd26a9ebc7cb32af321d380aa0ba7b35ddaf8b77c262afecf4b7df90c.
