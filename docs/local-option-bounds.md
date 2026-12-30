# Conditional S396. Can the scores move far enough to displace the original plan?

If [S395](local-option-lift.md) does not pass, keep its original legal menus and the 21 anonymous graphs known to be feasible. For Joint, Local and Shift subtract the score of the best layout with the target multigraph from the unconstrained optimum in that menu. Recover the latter from the autonomous decisions and recheck the scores. Reoptimize the graph-compatible choice separately for each arm. Use 0.0001 nats as the tolerance. Report the eight original hits and 13 reachable misses separately. Keep any failure unresolved.

For the 13 misses, separate wrong signs from insufficient magnitude. A candidate changes a subset of the original slots. Give each change the greatest advantage over the original option under the following perturbation families and optimize this optimistic score subject to graph compatibility.

* Selective. The original S395 Local term for each individual option can be retained, reduced, or removed. A changed slot can gain at most the positive part of its new option's term plus the negative part in magnitude of its original option's term.
* Bounded. Each option can receive any adjustment within plus or minus log 2. A changed slot can gain at most twice log 2.

Unchanged slots contribute zero advantage. The sum is attainable for any one fixed candidate against the original because the option perturbations are independent. A strict remaining deficit rules out the entire family for that image. An eliminated deficit only establishes competition with the original. Another layout could still win. Never count these reference-assisted comparisons as autonomous predictions. If Selective excludes enough cases to make the drawing gate impossible, drop selective damping. If Bounded also excludes enough, a subsequent scoring change must alter the features, interactions or score range. A permissive bound alone does not justify training.
