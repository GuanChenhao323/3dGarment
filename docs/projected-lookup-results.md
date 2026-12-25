# S222. The two simple controls remain competitive after projection

[Plan](projected-lookup.md) · [Replay](projected-lookup-replay.md) · [Scores](../reports/lookup_closure_scores.csv) · [Paired changes](../reports/lookup_closure_pairs.csv) · [T2 substitutions](../reports/lookup_closure_discordance.csv) · [Decision](../reports/lookup_closure_gate.csv)

Every policy received the same generated unclosed vectors and stitch plan. It acted during two construction steps and during projection with a 10 mm local budget relative to its own constructed drawing. This allows different total motion. We used independent geometric matching. No ease annotations were added. The [geometry training comparison](sewn-spacing-results.md) counts later annotations, which explains the different signed Joint count on identical Predicted coordinates.

| Policy on 500 | Complete | Signed verification | Signed Joint | Cut failures | T2 | Mean panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal |186|92|39|93|229|0.727684|0.768101|
| Local training lookup |184|111|54|96|183|0.728838|0.754396|
| Fixed at 1.10 on predicted sites and donors |182|109|56|84|181|0.733692|0.764351|
| Predicted |184|111|58|80|181|0.740994|0.769419|

Against Local, Predicted gained and lost four signed verifications each. It gained four signed Joint passes and lost none (+0.8 percentage points, 95% interval +0.19 to +1.57 over 262 signed target orders). It lost two T2 passes in total, gaining 16 and losing 18. Against Fixed it gained two signed verifications and two signed Joint passes without losses on either measure. Both intervals ran from zero to +0.91 points. T2 gained and lost two each. The paired checks therefore failed against both controls despite improvements in mean fidelity and fewer cutting failures.

## Which T2 cases were retained?

Of the 33 T2 wins by Predicted over Equal, Local retained 26 and Fixed retained 31. Of the 81 corresponding losses, Local recovered 17 and Fixed recovered one. These comparisons condition on discordance. They do not account for all changes on the remaining images.

On the 296 separated designs Predicted attained two signed Joint successes and each other arm attained zero. The corresponding T2 counts for Predicted, Local, Fixed and Equal were 11, 16, 10 and 66. On 111 unfamiliar contours the signed Joint counts were two, one, two and two. No arm completely matched a novel graph. Keep both Local and Fixed in future comparisons. The gain against Equal alone does not identify the contribution of numerical prediction.

Pilot `423aeb46`, full `2e1b6b05`.
