# S351. Both original timing arms preserved all initially clean cuts

[Plan](joint-initial-cut.md) · [Original transitions and union](../reports/joint_cut_origins.csv) · [Totals](../reports/joint_cut_totals.csv) · [Paired outcomes](../reports/joint_cut_pairs.csv)

On the same 500 development images we applied the [earlier safeguard](cut-before-solving-results.md) equally to both [timing policies](joint-command-drawings-results.md). AA uses image-predicted instructions while drawing, MA uses the training mode. Both execute image-predicted instructions. GA and GM use the corresponding starting drawing unless it fails the cut test, in which case they use Free coordinates. The selector sees the initial geometry and checks that commands and stitch addresses agree. It reads no solver results or references. The choices were sealed before joining the previous scores. Live inference would need one projection and up to one extra coordinate prediction per design. This analysis reused archived projections.

| Policy | Switched | T2 | Verified | Joint | Failed cuts | IoU | Stitch F1 | Chamfer mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AA |0|173|108|102|85|.742787|.768351|20.448|
| GA |87|170|108|102|62|.744558|.771872|16.711|
| MA |0|152|109|98|72|.737611|.772706|17.676|
| GM |76|149|109|98|60|.739152|.771609|17.078|
| Free A |0|115|87|82|75|.744822|.769722|16.576|

AA failed cutting before projection on 87 designs. Two became clean. All 413 clean designs remained clean. For MA the corresponding counts were 76, four and 424. These are design-level transitions. An individual defect may change within a failing design.

GA removed 23 cutting failures without adding one. GM removed 14 and introduced two relative to MA. In each arm three T2 passes were lost, with no gains. Every verified and joint decision was preserved. Both arms met the development criteria for retaining the safeguard as a candidate. This decision uses the whole population. Among 42 unfamiliar graphs mean stitch F1 fell from .543 to .515 for GM relative to MA, so the overall margin cannot be assumed for rare layouts.

GA versus GM still produced only four extra joint passes and two more cutting failures, missing two timing criteria. Even an oracle choosing among AA, MA and Free A could pass jointly on only 104 designs, two above GA. The union covers seven of 111 unfamiliar contours and one of 42 unfamiliar graphs, tying GA in both subsets. Switching among these drawings cannot recover another case in either subset. Further work should target the generated panel structures and addresses or generate genuinely new drawings. The protected comparison remains exploratory.

The totals file sums per-design IoU and F1 in millionths and contour distances in micrometres. Divide by the group size and scale before comparing means.

## Reproduction

Use the [S349 paths and predictions](joint-command-drawings-results.md#reproduction). Run the following sequence with the same environment and a single CPU thread. Each stage runs the pilot, verifies it, processes all 500 and replays all 500. The two selection tests and the grading integrity test use synthetic inputs.

```bash
set -e
for phase in select grade;do
 opt=()
 if [ "$phase" = grade ];then opt=(--receipt "$(sha256sum "$star/joint_cut_choice/all/done.json"|cut -d" " -f1)");fi
 for flag in "" "--published" "--full" "--full --published"; do
   python -m experiments.structure.joint_initial_cut "$star" "${opt[@]}" $flag
 done
done
python -m pytest -q tests/test_joint_initial_cut.py tests/test_joint_initial_cut_tables.py
```

Commit 8d31f465 implements the [plan](joint-initial-cut.md) in 6b12fd90. Selection receipts are 720819e6 and 0e23a8b8. Grading receipts are 99185d28 and 65f1e269.
