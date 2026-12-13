"""Supplementary_Information.pdf from paper/SI/Supplementary_Figures.md + Figure_S01-S25.png (xelatex, Arial, US Letter).

    python scripts/paper/build_si_pdf.py <out.pdf>

One figure per page with its legend underneath; Table S1 typeset inline; captions of Tables S2-S8 (data in the xlsx).
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SI = ROOT / "paper/SI"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else SI / "Supplementary_Information.pdf"

md = re.sub(r"<!--.*?-->", "", (SI / "Supplementary_Figures.md").read_text(), flags=re.S).strip()


def tex(s):
    s = s.replace("\\[", "[").replace("\\]", "]").replace("\\_", "_")
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    s = s.replace("→", r"{\arrowfont →}")
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    return s


blocks = [b.strip() for b in md.split("\n\n") if b.strip()]
TEXTH = 9.4 * 72          # usable page height in pt (0.8 in margins)
body, i = [], 0
while i < len(blocks):
    b = blocks[i]
    m = re.match(r"!\[[^\]]*\]\((Figure_S\d+\.png)\)", b)
    if b.startswith("### Fig. S"):
        i += 1; continue
    if m:
        cap = blocks[i + 1]; i += 2
        lines = len(cap) / 118 + 1.5                         # ~118 chars per line at 9 pt over 6.9 in
        h = max(TEXTH - lines * 11.2 - 24, 220)
        body.append("\\clearpage\n\\begin{center}\\includegraphics[width=\\linewidth,height=%.0fpt,keepaspectratio]{%s}\\end{center}\n"
                    "\\vspace{4pt}{\\small %s\\par}\n" % (h, (SI / m.group(1)).as_posix(), tex(cap)))
        continue
    if b.startswith("## "):
        body.append(("\\clearpage\n" if "tables" in b.lower() else "") + "\\section*{%s}\n" % tex(b[3:]))
    elif b.startswith("### "):
        body.append("\\subsection*{%s}\n" % tex(b[4:]))
    elif b.startswith("|"):
        rows = [r.strip().strip("|").split("|") for r in b.splitlines() if not re.match(r"^\|\s*-", r)]
        spec = "p{0.11\\linewidth}p{0.2\\linewidth}p{0.24\\linewidth}p{0.35\\linewidth}"
        t = ["{\\footnotesize\\renewcommand{\\arraystretch}{1.25}\\begin{longtable}{%s}\\toprule" % spec,
             " & ".join("\\textbf{%s}" % tex(c.strip()) for c in rows[0]) + "\\\\\\midrule"]
        t += [" & ".join(tex(c.strip()) for c in r) + "\\\\" for r in rows[1:]]
        body.append("\n".join(t) + "\\bottomrule\\end{longtable}}\n")
    else:
        body.append("{\\small %s\\par}\\medskip\n" % tex(b))
    i += 1

doc = r"""\documentclass[10pt]{article}
\usepackage[letterpaper,margin=0.8in]{geometry}
\usepackage{fontspec}\setmainfont{Arial}\setsansfont{Arial}\newfontfamily\arrowfont{Arial Unicode MS}
\usepackage{graphicx,longtable,booktabs,microtype}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}\pagestyle{plain}
\begin{document}
""" + "\n".join(body) + "\n\\end{document}\n"

with tempfile.TemporaryDirectory() as d:
    (Path(d) / "si.tex").write_text(doc)
    for _ in range(2):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "si.tex"], cwd=d, capture_output=True, text=True)
    log = (Path(d) / "si.log").read_text(errors="ignore")
    miss = sorted(set(re.findall(r"Missing character: There is no (.) ", log)))
    if miss or r.returncode:
        print("xelatex rc", r.returncode, "missing glyphs:", miss)
    over = re.findall(r"Overfull \\vbox", log)
    shutil.copy(Path(d) / "si.pdf", OUT)
print("wrote", OUT, "overfull vbox:", len(over))
