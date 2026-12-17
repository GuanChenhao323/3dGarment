"""Build the six-page research draft from development aggregates (ReportLab)."""

import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
BLACK = "#142F37"
SEA = "#026E68"
RED = "#AD442C"
LIGHT = "#EBF4F2"
GREY = "#495F68"
LINE = "#BDD0D0"
LEFT = 48
RIGHT = 547
WIDTH = RIGHT - LEFT
REPO = "https://github.com/GuanChenhao323/3dGarment/blob/research/intent-validation/"


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def row(name, **fields):
    (r,) = [r for r in read(name) if all(r[k] == v for k, v in fields.items())]
    return r


class Page:
    def __init__(self, c, page, section):
        self.c = c
        self.text(
            LEFT,
            805,
            "FREE-FORM SEWING PATTERNS     /     " + section.upper(),
            8,
            SEA,
            "Helvetica-Bold",
        )
        self.text(
            RIGHT,
            805,
            "DEVELOPMENT STUDY     /     18 DEC 2026",
            8,
            GREY,
            "Helvetica",
            True,
        )
        self.line(LEFT, 794, RIGHT, 794)
        self.line(LEFT, 41, RIGHT, 41)
        self.text(
            LEFT,
            25,
            "Research draft    /    Reserved paired evaluation pending",
            8,
            GREY,
        )
        self.text(RIGHT, 25, f"{page}    /    6", 8, BLACK, "Helvetica-Bold", True)
        self.y = 765

    def text(self, x, y, s, size=10, color=BLACK, font="Helvetica", right=False):
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        (self.c.drawRightString if right else self.c.drawString)(x, y, s)

    def line(self, x, y, u, v, color=LINE, w=0.6):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(w)
        self.c.line(x, y, u, v)

    def title(self, t):
        self.text(LEFT, self.y, t, 23, BLACK, "Times-Bold")
        self.y -= 16

    def heading(self, t):
        self.y -= 17
        self.text(LEFT, self.y, t, 12, SEA, "Helvetica-Bold")
        self.y -= 9

    def para(self, t, small=False, space=8):
        p = Paragraph(
            t,
            ParagraphStyle(
                "body",
                fontName="Helvetica" if small else "Times-Roman",
                fontSize=8.7 if small else 11.5,
                leading=12 if small else 14.8,
                textColor=HexColor(GREY if small else BLACK),
            ),
        )
        _, h = p.wrap(WIDTH, 780)
        self.y -= h
        p.drawOn(self.c, LEFT, self.y)
        self.y -= space

    def table(self, headers, records, xs, highlight=(), height=19):
        for i, values in enumerate([headers, *records]):
            self.y -= height
            if i == 0 or i in highlight:
                self.c.setFillColor(HexColor(BLACK if not i else LIGHT))
                self.c.rect(LEFT, self.y, WIDTH, height, fill=1, stroke=0)
            end = LEFT
            for j, (s, x) in enumerate(zip(values, xs, strict=True)):
                font = "Helvetica-Bold" if not i or i in highlight else "Helvetica"
                sx = LEFT + x
                width = self.c.stringWidth(str(s), font, 9)
                if j and sx - width < end + 3:
                    raise ValueError("Table overlap " + str(s))
                self.text(
                    sx,
                    self.y + height / 2 - 3,
                    str(s),
                    9,
                    "#FFFFFF" if not i else BLACK,
                    font,
                    j > 0,
                )
                end = sx if j else sx + width
            self.line(LEFT, self.y, RIGHT, self.y)
        self.y -= 9

    def footer(self, files):
        print("Last body coordinate", round(self.y))
        if self.y < 69:
            raise ValueError("Overflow")
        x = LEFT
        for label, file in files:
            self.text(x, 53, label, 8, SEA, "Helvetica-Bold")
            new = x + self.c.stringWidth(label, "Helvetica-Bold", 8)
            self.c.linkURL(REPO + file, (x, 50, new, 62), relative=0)
            x = new + 22
        if x - 22 > RIGHT:
            raise ValueError("Link overflow")
        self.c.showPage()


def opening(c):
    p = Page(c, 1, "Research question")
    p.title("Learning executable seam relations")
    p.y -= 11
    p.title("for free-form sewing patterns")
    p.y -= 7
    p.para(
        "<b>Abstract.</b> A stitch identifies two edges to sew together. It may leave their intended length difference ambiguous. We learn a directed instruction for each generated stitch from the drafting operations that produced the training pattern. A constrained projection acts on the predicted edges. We evaluate the result against independent construction instructions. In a paired study of 500 development images, the program generator passed the seam check on 108 designs, compared with 80 for raw geometry. A lookup learned from the same training declarations passed on 109 geometry outputs. The program model also lost stitch fidelity. We therefore study where execution helps on a fixed drawing and what still fails when the correct sewing plan is supplied."
    )
    p.heading("1    What should the solver preserve?")
    p.para(
        "Consider a 225 mm edge intended to meet a 180 mm band. Equalizing them removes the very difference that gives a gathered sleeve its fullness. Preserving both lengths on a plain seam would leave 45 mm of excess fabric. A generator needs to express which design was intended before a solver can correct the drawing."
    )
    y = p.y - 109
    c.setFillColor(HexColor(LIGHT))
    c.rect(LEFT, y, WIDTH, 109, fill=1, stroke=0)
    for i, (title, n, tip) in enumerate(
        [
            ("Plain join", 180, "Equal lengths"),
            ("Gathered join", 225, "1.25 times the band length"),
        ]
    ):
        x = LEFT + 17 + 244 * i
        p.text(x, y + 88, title, 11, BLACK, "Helvetica-Bold")
        for j, (length, color) in enumerate(((n, RED), (180, SEA))):
            yy = y + 63 - 22 * j
            p.line(x, yy, x + length * 0.66, yy, color, 3.2)
            for f in (0, 0.25, 0.5, 0.75, 1):
                xx = x + f * length * 0.66
                p.line(xx, yy - 4, xx, yy + 4, color, 1)
            p.text(x + 159, yy - 3, str(length) + " mm", 9, color, "Helvetica-Bold")
        p.text(x, y + 13, tip, 9, GREY)
    p.y = y - 8
    p.para(
        "<b>Figure 1.</b> One fixed receiving band (green) and two desired donor lengths (red). Ticks mark corresponding quarters. This constructed example illustrates two target relations, independent of the experimental data.",
        True,
    )
    p.heading("2    Design freedom and construction consistency")
    p.para(
        "GarmentCode [1] encodes how pieces depend on one another in the drafting procedure. The components implemented in that procedure determine what a designer can construct. A model drawing free contours can change the number, shape and connectivity of pieces. Our question is whether the output can carry the relations needed to keep those pieces compatible as their outlines vary."
    )
    p.para(
        "AIpparel [2] generates garment patterns from multimodal inputs. PatternGSL [3] exposes parameterized boundaries and stitch topology. SewFusion [4] separates discrete topology, including edge types, from continuous geometry. We isolate an additional decision at each generated stitch. Even with the two operands fixed, a plain seam, an ease allowance and a gather authorize different geometric changes."
    )
    p.para(
        "We evaluate two claims separately. Does predicting and executing relations improve independent seam checks? Does any gain persist against a training-only rule lookup while preserving contours, stitch partners and coverage of unfamiliar designs?"
    )
    p.para(
        "The study addresses seam relations on pairs of individual edges. It leaves general vertex constraints, darts and mirroring outside the learned rule language. A drawing can carry the same seam instructions through changes of geometry that preserve its stitch addresses.",
        True,
    )
    p.footer(
        [
            ("Extended methods", "paper/stitch_program.md"),
            ("Paired protocol", "docs/reserved-e1.md"),
            ("Development analysis", "docs/paired8-results.md"),
        ]
    )


def main_experiment(c):
    p = Page(c, 2, "Independent generation")
    p.title("From a generated pair to an executable rule")
    p.heading("3    Representation and projection")
    p.para(
        "Training records pair each stitched edge with the construction program's declaration. We index the declaration by its unordered pair of addresses, then recover the argument order from the operation. Each output entry refers to the corresponding generated stitch in sequence. The donor-side bit specifies which operand carries extra length. The sewing flip controls orientation independently."
    )
    p.para(
        "For a donor of arc length A and receiver of length B, define the directed residuals below. All lengths are measured in millimetres. An ease allowance e admits a range. A gather ratio r specifies a target."
    )
    p.table(
        ["Operation", "Accepted relation at zero residual", "Residual"],
        [
            ["Plain", "A = B", "|A - B|"],
            ["Ease", "B <= A <= (1 + e) B", "max(0, A / (1 + e) - B, B - A)"],
            ["Gather", "A = r B", "|A / r - B|"],
        ],
        [7, 264, 490],
        height=17,
    )
    p.para(
        "The local solver linearizes length changes at shared vertices. It freezes endpoints incident to circular arcs, restricts each movable vertex to 10 mm of L1 displacement and tests the step and its halvings against nonlinear lengths. A step must reduce excess error while protecting previously satisfied predictions. The test cannot protect a correct design from an incorrect prediction."
    )
    p.heading("4    Matched image generation")
    p.para(
        "We fit two Qwen3-VL-8B adapters to the same 10,000 designs from the GarmentCodeData pipeline [5]. Both receive the same image and prompt and generate contours and partners independently. Program also emits the instruction stream. We use grammar-constrained greedy decoding capped at 8,192 tokens. Geometry rejected 26 generations and Program rejected 32. All remain in the denominator."
    )
    records = []
    for arm in ("geometry", "program"):
        for method in ("raw", "equal", "procedure", "emitted"):
            if arm == "geometry" and method == "emitted":
                continue
            key = arm + "_" + method
            d = (
                row("paired8_generation_scores", support="all", method=key)
                if method == "raw"
                else row("paired8_lookup_scores", method=key)
            )
            records.append(
                [
                    arm.title() + " / " + method,
                    d["t2"],
                    d["strict"],
                    d["verified"],
                    "-" if method == "raw" else d["joint"],
                    *(f"{int(d[k]) / 1e6:.4f}" for k in ("iou_ppm", "f1_ppm")),
                ]
            )
    p.table(
        ["Drawing / policy", "T2", "Strict", "Verified", "Joint", "IoU", "Stitch F1"],
        records,
        [7, 175, 225, 291, 341, 411, 490],
        (3, 7),
        17,
    )
    p.para(
        "<b>Table 1.</b> Counts out of 500 designs, with mean panel IoU and stitch F1. Equal targets every join as plain. Procedure uses a training-only lookup at generated addresses. Raw outputs have no executed program.",
        True,
    )
    p.para(
        "<b>Evaluation.</b> T2 requires at least one matched seam, evaluation of all generated seams and a pass under the frozen checker. Unmatched predictions receive equality for checking. Strict requires complete initial correspondence too. Verification also requires clean cutting, directed residuals within 3 mm and stable directed rematching. Joint success additionally requires recovery of every reference request within tolerance and satisfaction of the predicted program."
    )
    p.para(
        "Each generator supplies its own pairs. Of 14,266 reference stitches, initial matching covered 7,823 for Geometry and 7,632 for Program. The complete initial matches numbered 141 and 126.",
        True,
    )
    p.footer(
        [
            ("Generation scores", "reports/paired8_generation_scores.csv"),
            ("Lookup controls", "reports/paired8_lookup_scores.csv"),
            ("Paired differences", "reports/paired8_generation_contrasts.csv"),
        ]
    )


def attribution(c):
    p = Page(c, 3, "Attribution")
    p.title("Where does the apparent gain come from?")
    p.heading("5    Changing the drawing versus changing its instructions")
    p.para(
        "Program with execution gained 37 T2 passes and lost nine against raw Geometry. The paired gain was 5.6 percentage points. Requiring complete initial correspondence reduced it to 2.8 points. Mean stitch F1 fell by 0.0238 (95% interval -0.0462 to -0.0020) and panel IoU fell by 0.0110 (-0.0290 to +0.0063). The seam gain alone cannot establish the proposed combination of accuracy and design freedom."
    )
    p.para(
        "Against Geometry with Procedure, the same Program outputs gained 19 T2 passes and lost 20. The two approaches each verified 76 garments, sharing 61. Fixing the Program drawing instead shows a clear difference against equality and a smaller difference against Procedure."
    )
    data = []
    for baseline, metric, lab in (
        ("geometry_raw", "t2", "Geometry / raw"),
        ("geometry_procedure", "t2", "Geometry / procedure"),
        ("geometry_procedure", "verified", "Geometry / procedure"),
        ("program_equal", "verified", "Program / equal"),
        ("program_procedure", "verified", "Program / procedure"),
        ("program_procedure", "joint", "Program / procedure"),
    ):
        raw = baseline == "geometry_raw"
        d = row(
            "paired8_generation_contrasts" if raw else "paired8_lookup_pairs",
            support="all",
            method="program_predicted" if raw else "program_emitted",
            control=baseline,
            metric=metric,
        )
        delta, lo, hi = [int(d[k]) / 10000 for k in ("ppm", "lo_ppm", "hi_ppm")]
        data.append(
            [
                lab,
                metric.upper() if metric == "t2" else metric.title(),
                d["higher"],
                d["lower"],
                f"{delta:+.1f}",
                f"{lo:+.1f} to {hi:+.1f}",
            ]
        )
    p.table(
        ["Control", "Measure", "Gained", "Lost", "Change", "95% interval"],
        data,
        [7, 214, 278, 328, 395, 491],
        (1, 5),
        17,
    )
    p.para(
        "<b>Table 2.</b> Each row subtracts a control from Program with emitted instructions on the same 500 images. Changes are percentage points. Intervals resample paired designs 10,000 times. Development decisions used these images repeatedly. The comparisons are exploratory.",
        True,
    )
    p.para(
        "<b>Source consistency.</b> At 0.5 mm, 161 of the 500 original unrounded patterns met every checked constraint. On these simpler designs Program and Geometry with Procedure each passed T2 on 60. On the remaining 339 they passed on 48 and 49. The screen was applied after prediction. A disagreement between a source contour and a declaration cannot identify which one is at fault."
    )
    p.heading("6    The gap between a valid drawing and a valid program")
    p.para(
        "On fixed Program outputs, emitted instructions repaired 332 independent failures and introduced 140. They recovered 6,557 individual instructions, fewer than Procedure's 6,604, yet yielded six additional joint successes with no joint losses. Mean seam accuracy gives little weight to whether the last missed requirement on a garment is resolved."
    )
    p.para(
        "A second experiment held a smaller image generator's proposed geometry and partners fixed. Choosing whole bundles by training frequency increased the number of verified garments from 82 to 87 relative to choosing amounts per position. All 87 satisfied their own instructions. Ten failed to reproduce the target program. Four previously successful designs kept verification but lost the program. Joint success fell from 78 to 77. This separate comparison varies both type and amount."
    )
    p.heading("7    Missing structure constrains the effect of a solver")
    p.para(
        "Neither 8B generator completely matched any of the 111 designs with signed contours absent from training. A vertex update cannot add a missing partner. We next intervene on structure in the smaller drawing model to isolate what happens after a correct plan becomes available."
    )
    p.footer(
        [
            ("Rule contrasts", "reports/paired8_lookup_pairs.csv"),
            ("Transitions", "reports/context_intersections.csv"),
            ("Frozen policies", "docs/context-execution.md"),
        ]
    )


def supplied(c):
    p = Page(c, 4, "Supplied structure")
    p.title("Can a correct plan unlock a usable drawing?")
    p.heading("8    Separating structural coverage from drawing accuracy")
    stats = row("witness_design")
    p.para(
        "A panel graph records which pieces touch and how many times, including self-stitches. A signed contour additionally preserves cyclic successors, free edges, seam partners and flips. Among 42 development designs whose panel graph was absent from training, nine image planners together proposed the correct signed contour on five. Recombining their top two local choices with reference access covered 13. Searching all training options covered 40."
    )
    p.para(
        f"We paired the 42 designs without replacement to 42 familiar graphs by minimizing the sum of absolute panel-count and stitch-count differences. Both counts matched on {stats['same_counts']} pairs. Summed differences were {stats['panels_abs_diff']} panels and {stats['stitches_abs_diff']} stitches. Matching on size leaves potential differences in construction complexity."
    )
    p.para(
        "<b>Autonomous</b> uses the image planner's own structure. <b>Witness</b> supplies one exact plan per reachable design, counting both unavailable plans as failures. <b>Direct</b> supplies the target structure in sorted panel order, even where the vocabulary cannot encode it. <b>Shift</b> replaces only Direct's image with the next image in the 500. Edge counts, endpoint addresses and sewing orientation enter the model. Reference coordinates and curve parameters stay hidden."
    )
    p.para(
        "The frozen drawing model predicts edge vectors and closes each contour in two passes. The Separate reader can request equality and gathering. A shared-vertex solver uses a 10 mm L1 budget. The last row in each group transfers <b>declared</b> relations onto Direct's initial drawing using the independent match, with equality on unassigned joins. Only this last projection receives target requests."
    )
    data = []
    for group, label in (("novel", "Novel"), ("familiar", "Familiar")):
        for arm, name in (
            ("joint", "Autonomous"),
            ("witness", "Witness"),
            ("direct", "Direct"),
            ("shift", "Shift"),
            ("declared", "Declared"),
        ):
            if group == "familiar" and arm == "witness":
                continue
            a = row("witness_scores", support=group, method=arm)
            data.append(
                [
                    label + " / " + name,
                    *(
                        a[k]
                        for k in ("complete", "t2", "verified", "full_rule", "joint")
                    ),
                    *(f"{int(a[k]) / 1e6:.3f}" for k in ("iou_ppm", "f1_ppm")),
                ]
            )
    p.table(
        [
            "Graph / input",
            "Full match",
            "T2",
            "Verified",
            "Program",
            "Joint",
            "IoU",
            "F1",
        ],
        data,
        [7, 184, 220, 277, 341, 391, 441, 491],
        (3, 7),
        18,
    )
    p.para(
        "<b>Table 3.</b> Each row includes all 42 designs of its group. Full match is measured before projection. Program requires every target request, including its amount within tolerance. Recovered instructions in Declared are supplied by construction. Only Autonomous evaluates image-only generation.",
        True,
    )
    w = row("witness_pairs", support="novel", method="shift", metric="complete")
    d = row("witness_pairs", support="matched", method="novel", metric="complete")
    p.para(
        f"On novel designs the aligned image gained {w['lower']} complete matches and lost {w['higher']} relative to the shifted image. Direct and Witness used identical streams on {stats['same_actions']} of the 40 reachable designs. In the paired Direct comparison, {d['lower']} pairs matched completely only on the familiar side and {d['higher']} only on the novel side."
    )
    p.para(
        "The 40 repeated streams are one source of evidence. On the 42 novel Direct drawings, 36 satisfied their own requests, 22 failed cutting checks and just one passed verification. Transferring reference requests on the same starting drawings preserved that single success without adding another."
    )
    p.footer(
        [
            ("Intervention protocol", "docs/exact-witness.md"),
            ("Structural reach", "reports/local_recombination.csv"),
            ("Drawing scores", "reports/witness_scores.csv"),
            ("Paired results", "reports/witness_pairs.csv"),
        ]
    )


def mechanism(c):
    p = Page(c, 5, "Mechanism and limits")
    p.title("How much can reassignment repair?")
    p.heading("9    A lower bound under a single signed correspondence")
    p.para(
        "A geometric match may exchange two similar pieces. We therefore grant an evaluator every correspondence that preserves the complete signed contour. On each seam define R as a wrong predicted request and E as exclusion by the endpoint bound. For E, each endpoint moves independently within 10 mm L1 and each curve retains its arc-to-chord ratio. If even the closest possible directed lengths miss by more than 3 mm, that seam needs a different starting drawing or a change in these assumptions."
    )
    p.para(
        "For each compatible pair of connected components, enumerate rotations preserving successors and partners. Set the pair cost to the fewest seams with either R or E under a single rotation. A minimum-cost bijection then assigns repeated components within each canonical type. Summing these costs is exact for this count. Every admissible map induces one such component assignment, and chosen local maps on disjoint components combine without reusing a target. Minimizing R and E separately could select incompatible maps."
    )
    table = []
    for group in ("novel", "familiar"):
        for arm in ("direct", "shift"):
            v = row("witness_maps", support=group, method=arm, subset="all")
            r = row("witness_minimum", support=group, method=arm, subset="all")
            table.append(
                [
                    group.title() + " / " + arm.title(),
                    v["n"],
                    v["program"],
                    v["endpoint"],
                    v["required"],
                    v["common"],
                    r["required"] + " / " + r["targets"],
                ]
            )
    p.table(
        ["Group / plan", "Valid", "No R", "No E", "Neither", "Achieved", "Min. errors"],
        table,
        [7, 156, 205, 251, 312, 388, 490],
        (1, 3),
        18,
    )
    p.para(
        "<b>Table 4.</b> No R and No E count drawings with a map avoiding each fault. Neither requires a common map. Achieved requires correct requests and actual projected lengths on one map. The final column gives the minimum combined error count over all valid seams. These diagnostics cannot replace the independent geometric checks.",
        True,
    )
    a = row("witness_maps", support="novel", method="direct", subset="incomplete")
    b = row("witness_maps", support="novel", method="direct", subset="all")
    p.para(
        f"Among {a['n']} incomplete novel Direct drawings, {a['panel']} required higher panel assignment cost. One admitted a tie and {a['limited']} reached the 20,000-map cap in this separate assignment test. The signed bounds are uncapped. In {int(a['n']) - int(a['endpoint'])} of the {a['n']}, every signed map contained an excluded seam. Of {b['n']} novel drawings, {b['needs_ease']} required ease, which the Separate reader cannot express."
    )
    p.para(
        "The minimum joint error count equaled the minimum request error count on all 42 novel Direct drawings, totaling 581. Each therefore admits a map minimizing request errors where all endpoint exclusions (at least 215 in total) occur on wrong requests. Does executing those requests during initial closure cause the obstruction?"
    )
    p.heading("Where do the request errors arise?")
    counts = row("witness_minimum", support="novel", method="direct", subset="all")
    y = p.y - 13
    for j, (name, key) in enumerate(
        (
            ("Wrong family", "family"),
            ("Family or side", "direction"),
            ("Including amount", "program"),
            ("Endpoint exclusion", "endpoint"),
            ("Either fault", "required"),
        )
    ):
        v = int(counts[key])
        yy = y - 17 * j
        p.text(LEFT, yy, name, 9, GREY)
        p.line(169, yy + 3, 169 + v * 0.54, yy + 3, RED if j == 3 else SEA, 8)
        p.text(525, yy, str(v), 9, BLACK, "Helvetica-Bold", True)
    p.y = y - 79
    p.para(
        "<b>Figure 2.</b> Minimum counts over 2,194 intended seams on the novel Direct drawings. Each row permits its own optimal correspondence. Either fault counts wrong requests or endpoint exclusions once per affected seam.",
        True,
    )
    p.footer(
        [
            ("Map protocol", "docs/witness-obstructions.md"),
            ("Counts", "reports/witness_maps.csv"),
            ("Seam minima", "reports/witness_minimum.csv"),
            ("Implementation", "scripts/witness_obstructions.py"),
        ]
    )


def timing(c):
    p = Page(c, 6, "Intervention")
    p.title("What changes when rules guide the drawing?")
    p.heading("10    Intervening before the contour closes")
    p.para(
        "For each Direct plan, we freeze the image, stitch addresses, edge vectors and curve parameters. Before two passes of contour closure, we vary the target lengths assigned to the sewn edges. The original prediction must reproduce the saved initial coordinates exactly. Each resulting drawing receives the same endpoint test. This intervention changes initial construction, with no final solver or geometric rematching."
    )
    p.para(
        "Declared uses the true rule at every supplied address, including the donor and amount. Gather only replaces ease with equality. Permuted shifts all declarations by one stitch in the same design, retaining the distribution of amounts. These three controls have access to reference information. The model receives no target coordinates or measured edge lengths."
    )
    data = []
    for tag in ("novel", "familiar"):
        for arm, label in (
            ("predicted", "Predicted"),
            ("equal", "Equal"),
            ("declared", "Declared"),
            ("gather", "Gather only"),
            ("permuted", "Permuted"),
        ):
            v = row("witness_closure", support=tag, method=arm)
            data.append(
                [
                    tag.title() + " / " + label,
                    *(
                        v[k]
                        for k in (
                            "minimum",
                            "fixed",
                            "over",
                            "unblocked",
                            "cut",
                            "rejected",
                        )
                    ),
                ]
            )
    p.table(
        [
            "Group / rule",
            "Min.",
            "Fixed",
            "Over 3 mm",
            "Unblocked",
            "Cut fail",
            "Rejected",
        ],
        data,
        [7, 163, 213, 298, 375, 432, 491],
        (3, 8),
        17,
    )
    p.para(
        "<b>Table 5.</b> Minimum exclusions over signed maps, exclusions on the supplied addresses, and actual initial seam violations on those addresses count seams. The remaining columns count designs out of 42. Unblocked means a map escapes all individual exclusions. It does not ensure a simultaneous solution or clean cutting.",
        True,
    )
    p.para(
        "With correct declarations the minimum number of excluded seams fell from 215 to 21 on novel designs. Thirty-one newly cleared the bound and none lost it. Gather only achieved the same reduction within one seam. Misplacing the same declarations raised exclusions to 445. Three designs gained cutting failures and one recovered under correct declarations. These results isolate the role of early allocation under supplied plans and rules. Learning that allocation remains open."
    )
    p.heading("11    Scope of the evidence")

    p.para(
        "On fixed Program drawings predicted relations improved verification over equality. The trained lookup remains competitive across generators. Novelty here is relative to training. Coverage beyond the drafting library, physical fit and the reserved 2,000-image test remain open. Clearing the endpoint bound cannot certify feasibility because adjacent edges share vertices."
    )
    p.heading("References")
    for n, (key, s) in enumerate(
        (
            ("2306.03642", "Korosteleva and Sorkine-Hornung. GarmentCode. 2023."),
            ("2412.03937", "Nakayama et al. AIpparel. 2024."),
            ("2606.24564", "Li et al. PatternGSL. 2026."),
            ("2609.23548", "Lin et al. SewFusion. 2026."),
            ("2405.17609", "Korosteleva et al. GarmentCodeData. 2024."),
        ),
        1,
    ):
        p.para(
            f'[{n}] {s} <link href="https://arxiv.org/abs/{key}" color="{SEA}">arXiv {key}</link>',
            True,
            1,
        )
    p.footer(
        [
            ("Experiment protocol", "docs/witness-closure.md"),
            ("Closure results", "reports/witness_closure.csv"),
            ("Replication", "docs/exact-witness-results.md"),
        ]
    )


def build(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    c = Canvas(str(path), pagesize=(595, 842), invariant=1)
    c.setTitle("Learning executable seam relations for free-form sewing patterns")
    c.setAuthor("guanchenhao")
    for fn in (opening, main_experiment, attribution, supplied, mechanism, timing):
        fn(c)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
