# A compatible panel slot rarely identifies the required outline

[Protocol](panel-library.md) · [Outcomes](../reports/panelbank_counts.csv) · [Coverage](../reports/panelbank_support.csv) · [Decision](../reports/panelbank_gate.csv)

We supplied every stitch, orientation and edge position. The drawing model still generated the starting vertices. For each panel we could substitute an entire training outline with the same cyclic pattern of sewn and free slots. A centered vertex distance retained physical scale, and we copied the actual curves. No final solver or independent prediction of topology entered this test. The two target queries used validation coordinates to select training panels.

| Novel designs, n = 42 | Complete correspondence | Cut failures | Complete and cut clean | Failing supplied seams / 2,194 | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original Direct | 5 | 23 | 2 | 557 | .697 | .711 |
| Nearest to predicted vertices | 4 | 14 | 4 | 1,400 | .702 | .688 |
| Nearest to target among predicted top 32 | 6 | 15 | 4 | 1,254 | .752 | .787 |
| Nearest to target across bank | 14 | 18 | 10 | 938 | .891 | .895 |
| Original target geometry | 42 | 14 | 28 | 95 | 1 | 1 |

All 828 novel and 756 matched familiar panel slots had training support. On novel inputs, the exact same training record and origin as the full target query appeared first 32 times, within eight 105 times and within 32 only 212 times. This counts identity and can understate shape agreement when candidates tie. Of 14 complete matches using the full target query, only five remained complete in the restricted search. Unrestricted target queries reached the same 14/42 count on the familiar designs. These comparisons describe two small matched sets, with no randomized novelty assignment.

The four-design pilot gained two complete matches with ordinary retrieval. Across 42 novel designs that arm gained two and lost three. Its lower cut count came with many more seam violations. The unrestricted reference query met the 14-match screen, but the restricted query failed both conditions. Do not deploy this discrete retrieval rule. The [feasibility test](panel-library-compatibility.md) asks if any coordinated selection can satisfy the actual seam instructions without editing outlines.

## Replay

Revision 321345a6. From the repository with the scripts directory and GarmentCode on PYTHONPATH, run `experiments/structure/panel_library.py ROOT PAIRED REFERENCES` on the archived [dimension study](witness-dimensions-results.md) with `--first`, then without, and use `--published` for a full recomputation after publication. Pilot 15ccc47d, full f0f1d09e. Training panel identifiers, queries and picks stay private.
