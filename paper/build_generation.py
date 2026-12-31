"""Build the current generation study with acmart. Older repair manuscripts are separate."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/GuanChenhao323/3dGarment/blob/research/intent-validation/"
HEADER = r"""\documentclass[sigconf,nonacm,balance=true]{acmart}
\setcopyright{none}
\settopmatter{printacmref=false,printfolios=true}
\acmDOI{}
\setcitestyle{numbers,sort&compress}
\definecolor{sea}{HTML}{075F64}
\AtBeginDocument{\hypersetup{colorlinks=true,linkcolor=sea,citecolor=sea,urlcolor=sea}}
\begin{document}
\setlength{\emergencystretch}{2em}
"""
PATTERN = re.compile(r"(\$[^\n$]+\$|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*)")
FIGURES = (
    "one_stitch",
    "free_competition",
    "fidelity_survival",
    "height_routing",
    "gather_attrition",
    "panel_swap",
    "closure_transfer",
    "sewn_order_transfer",
    "locked_response",
    "discordant_assembly",
)
BRIEF_FIGURES = (
    "one_stitch",
    "seam_contrasts",
    "free_competition",
    "discordant_assembly",
)


def clean(s):
    escaped = re.sub(r"([&#_%{}])", r"\\\1", s)
    return (
        escaped.replace("−", r"\ensuremath{-}")
        .replace("±", r"\ensuremath{\pm}")
        .replace("·", r"\textperiodcentered{}")
        .replace("’", "'")
    )


def link(url, label):
    return r"\href{" + url.replace("#", r"\#") + "}{" + label + "}"


class Paper:
    def __init__(self, brief=False):
        self.brief = brief
        self.figures = BRIEF_FIGURES if brief else FIGURES
        self.refs = json.loads(
            (HERE / "generation_sources.json").read_text(encoding="utf8")
        )
        self.keys = {v["url"]: k for k, v in self.refs.items()}
        self.cited = []

    def inline(self, s):
        def token(t):
            if t.startswith("$"):
                return t
            if t.startswith("*"):
                n = 2 if t.startswith("**") else 1
                return (
                    (r"\textbf{" if n == 2 else r"\emph{") + self.inline(t[n:-n]) + "}"
                )
            label, url = t[1:-1].split("](", 1)
            ref = re.match(r"https://arxiv.org/(?:abs|html)/([0-9.]+)", url)
            key = ref[1] if ref else self.keys.get(url)
            if key:
                if key not in self.cited:
                    self.cited.append(key)
                return clean(label) + r"~\cite{r" + key + "}"
            if not url.startswith("https://"):
                file, sep, anchor = url.partition("#")
                p = (HERE / file).resolve()
                if not p.is_file():
                    raise ValueError(url)
                url = REPO + p.relative_to(HERE.parent).as_posix() + sep + anchor
            return link(url, clean(label))

        return "".join(
            token(t) if j % 2 else clean(t) for j, t in enumerate(PATTERN.split(s))
        )

    def bibliography(self):
        if not set(self.cited) <= set(self.refs) or (
            not self.brief and set(self.refs) != set(self.cited)
        ):
            raise ValueError("Citations and source list disagree")
        lines = [r"\begin{thebibliography}{99}"]
        if not self.brief:
            lines.insert(0, r"\clearpage\balance")
            # Keep individual entries intact when the long bibliography spans pages.
            lines.append(r"\interlinepenalty=10000")
        for k in self.cited:
            v = self.refs[k]
            authors = v["authors"].rsplit(", ", 1)
            text = clean(" and ".join(authors) + f". {v['year']}. ")
            title = link(v["url"], clean(v["title"]))
            lines.append(
                r"\bibitem{r"
                + k
                + "} "
                + text
                + title
                + r". \emph{"
                + clean(v["source"])
                + "}."
            )
        return "\n".join([*lines, r"\end{thebibliography}"])

    def table(self, p, caption):
        rows = [[v.strip() for v in s.strip("|").split("|")] for s in p.splitlines()]
        n = len(rows[0])
        if n not in (8, 3) or not all(len(row) == n for row in rows):
            raise ValueError("Invalid table")
        env = "table*" if n == 8 else "table"
        spec = "llrrrrrr" if n == 8 else "lrr"
        caption = re.sub(r"^\*\*Table \d+\.\*\* ", "", caption)
        body = [
            r"\begin{" + env + "}[t]",
            r"\caption{" + self.inline(caption) + "}",
            r"\centering\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}" + spec + r"@{}}",
            r"\toprule",
            " & ".join(map(clean, rows[0])) + r"\\ \midrule",
        ]
        for i, row in enumerate(rows[2:]):
            if i and row[0] != rows[i + 1][0] and n == 8:
                body.append(r"\midrule")
            body.append(" & ".join(map(clean, row)) + r"\\")
        return "\n".join([*body, r"\bottomrule\end{tabular*}", r"\end{" + env + "}"])

    def figure(self, p, caption):
        alt, src = p[2:-1].split("](", 1)
        name = Path(src).stem
        if name not in self.figures:
            raise ValueError("Unknown figure")
        env = "teaserfigure" if name == "one_stitch" else "figure*"
        width = ".98" if name == "one_stitch" else ".93"
        if self.brief and name == "free_competition":
            width = ".85"
        if self.brief and name == "discordant_assembly":
            width = ".78"
        return "\n".join(
            [
                r"\begin{" + env + "}",
                r"\centering\includegraphics[width="
                + width
                + r"\textwidth]{"
                + name
                + ".pdf}",
                r"\caption{" + self.inline(caption) + "}",
                r"\Description{" + clean(alt) + "}",
                r"\end{" + env + "}",
            ]
        )

    def generate(self):
        source = HERE / ("brief.md" if self.brief else "manuscript.md")
        blocks = source.read_text(encoding="utf8").strip().split("\n\n")
        if self.brief:
            # Queue two-column floats on the page preceding their discussion.
            for prefix, anchor, count in (
                ("| Drawing |", "**Matching protocol.", 2),
                ("![Paired changes", "**Matching protocol.", 2),
                ("![Subdivision of unsewn", "**How many structures", 2),
                ("![Seven paired simulations", "### 5.3", 1),
            ):
                j = next(i for i, s in enumerate(blocks) if s.startswith(prefix))
                block = blocks[j : j + count]
                del blocks[j : j + count]
                pos = next(i for i, s in enumerate(blocks) if s.startswith(anchor))
                blocks[pos:pos] = block
        title, status, abstract, summary = blocks[:4]
        if abstract != "## Abstract" or "reserved" not in status:
            raise ValueError("Manuscript header")
        top = [
            HEADER,
            r"\title["
            + (
                "Executable seam relations"
                if self.brief
                else "Learning executable seam relations"
            )
            + "]{"
            + clean(title[2:])
            + "}",
            r"\subtitle{" + clean(status[1:-1]) + "}",
            r"\author{guanchenhao}",
            r"\renewcommand{\shortauthors}{guanchenhao}",
            r"\begin{abstract}" + self.inline(summary) + r"\end{abstract}",
            r"\keywords{sewing patterns, geometric constraints, garment generation}",
        ]
        body = [r"\maketitle"]
        it = iter(blocks[4:])
        for p in it:
            if p.startswith("#"):
                level, head = re.fullmatch(r"(###?) [\d.]+ (.*)", p).groups()
                if self.brief and head == "Discussion":
                    body.append(r"\balance")
                body.append(
                    (r"\section{" if level == "##" else r"\subsection{")
                    + self.inline(head)
                    + "}"
                )
            elif p.startswith("|"):
                body.append(self.table(p, next(it)))
            elif p.startswith("!["):
                if "one_stitch.svg" in p:
                    top.append(
                        self.figure(
                            p, next(it).removeprefix("*Figure 1. ").removesuffix("*")
                        )
                    )
                elif "locked_response.svg" in p:
                    body.append(
                        self.figure(
                            p,
                            "Local editing under a fixed movement budget. "
                            + next(it).strip("*"),
                        )
                    )
                elif "discordant_assembly.svg" in p:
                    body.append(
                        self.figure(
                            p,
                            "Paired XPBD outcomes for the seven designs where Emitted and Procedure disagreed on independent verification. Both projections used the same starting drawing and placements.",
                        ),
                    )
                else:
                    caption = next(it)
                    if not (caption.startswith("*") and caption.endswith("*")):
                        raise ValueError("Missing figure caption for " + p)
                    body.append(self.figure(p, caption[1:-1]))
            elif p.startswith("$$"):
                math = p[2:-2].strip()
                if math.startswith("d_"):
                    math = (
                        r"\begin{aligned}"
                        + math.replace("=", "&=").replace(r",\qquad", r",\\")
                        + r"\end{aligned}"
                    )
                body.append(r"\[" + math + r"\]")
            elif p.startswith(("1. ", "* ")):
                env = "enumerate" if p.startswith("1.") else "itemize"
                body.append(r"\begin{" + env + "}")
                for line in p.splitlines():
                    body.append(r"\item " + self.inline(line.split(" ", 1)[1]))
                body.append(r"\end{" + env + "}")
            else:
                body.append(self.inline(p))
        return "\n\n".join([*top, *body, self.bibliography(), r"\end{document}", ""])


def build(output, brief=False):
    import pymupdf

    if output.suffix.lower() != ".pdf":
        raise ValueError("Specify the destination PDF")
    article = Paper(brief=brief)
    tex = article.generate()
    with tempfile.TemporaryDirectory(prefix="generation-acm-") as scratch:
        tmp = Path(scratch)
        (tmp / "study.tex").write_text(tex, encoding="utf8")
        for name in article.figures:
            with pymupdf.open(str(HERE / (name + ".svg"))) as source:
                (tmp / (name + ".pdf")).write_bytes(source.convert_to_pdf())
        for _ in range(2):
            cmd = [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-no-shell-escape",
                "study.tex",
            ]
            proc = subprocess.run(
                cmd,
                check=False,
                cwd=tmp,
                capture_output=True,
                env={**os.environ, "SOURCE_DATE_EPOCH": "1797811200"},
                timeout=100,
            )
            if proc.returncode:
                raise RuntimeError(
                    proc.stdout.decode("utf8", "replace")[-1250:]
                    + proc.stderr.decode("utf8", "replace")[-360:]
                )
        log = (tmp / "study.log").read_text(encoding="utf8", errors="replace")
        warnings = re.findall(
            r"^.*(?:Overfull|undefined|not found|Missing character|multiply defined).*$",
            log,
            re.MULTILINE,
        )
        if warnings:
            print("\n".join(warnings[:20]))
        with pymupdf.open(str(tmp / "study.pdf")) as doc:
            print("pages", len(doc), "links", sum(len(p.get_links()) for p in doc))
            if any("??" in p.get_text() for p in doc) or "undefined references" in log:
                raise ValueError("Unresolved cross-reference")
        shutil.copyfile(tmp / "study.pdf", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--brief", action="store_true", help="Build the focused development paper"
    )
    args = cli.parse_args()
    build(args.output, brief=args.brief)
