# S205. Supervision across sewn edges did not improve their placement

[Protocol](sewn-spacing-training.md) · [Replay and subgroup audit](sewn-spacing-replay.md) · [Scores](../reports/sewn_spacing_scores.csv) · [Pairs](../reports/sewn_spacing_pairs.csv) · [Location](../reports/sewn_spacing_location.csv) · [RMS differences](../reports/sewn_spacing_rms.csv) · [Decision](../reports/sewn_spacing_gate.csv)

The same image-conditioned generator drew each of 500 patterns. We kept its plans, curve types, instructions and final 10 mm projection. Chord supervised individual sewn-edge lengths. Spacing used the distances between endpoints on different sewn edges within a panel. Both additions used the same edge pairs. All three arms returned 500 valid drawings without a solver failure or rejected request.

| Training | Complete match | Signed verification | Signed Joint | Cut failures | T2 | Mean panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free |184|111|87|80|181|0.740994|0.769419|
| Chord |185|112|88|75|182|0.741208|0.771725|
| Spacing |189|112|88|80|183|0.741278|0.770239|

Spacing gained eight complete matches and lost three against Free. The net change was +1.0 percentage point with a 95% paired interval from −0.2 to +2.4. For signed Joint it gained three and lost two (+0.2, −0.6 to +1.0). Chord and Spacing passed signed Joint on exactly the same designs. On unfamiliar contours the number fell from three of 111 under Free to two under either training change. All three models failed to match any of the 42 novel graphs completely.

## Fixed correspondence

On the 301 designs with a signed correspondence, Free, Chord and Spacing had median rigid endpoint RMS of 29.574, 29.553 and 29.599 mm. Spacing minus Free was +0.026 mm (95% paired interval −0.724 to +0.498) before rounding the individual medians. Violations between distinct edges occurred in 272, 274 and 273 patterns respectively. At least one obstruction occurred in 272, 274 and 274. In the 17 original Joint passes whose only obstruction was between edges, Spacing reduced the between-edge count to 15, but 16 still had some obstruction.

The intervention passed the fidelity, cutting and signed-score criteria but missed both placement requirements. Keep Free. The independently rematched count can rise while the original sewn endpoints remain misplaced. Pilot `a7135926`, full `c871855c`.
