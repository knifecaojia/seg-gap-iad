#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compile.py — LaTeX compilation helper for the companion paper.

Runs the standard pdflatex -> bibtex -> pdflatex x2 sequence on the paper's
main .tex, using the same directory layout understood by paths.py
(override with SGAP_PAPER_DIR or --paper_dir).

Usage:
    python src/compile.py                         # default: main_short_p1.tex
    python src/compile.py --tex main.tex
    python src/compile.py --paper_dir /path/to/paper --tex main.tex
    python src/compile.py --engine latexmk        # use latexmk if available
"""
import argparse
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import paper_dir


def run(cmd, cwd):
    print(f"[compile] $ {' '.join(cmd)}  (cwd={cwd})")
    return subprocess.call(cmd, cwd=cwd)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper_dir", default=None, help="paper 目录 (默认: paths.py 解析)")
    ap.add_argument("--tex", default="main_short_p1.tex", help="主 .tex 文件名")
    ap.add_argument("--engine", default="pdflatex", choices=["pdflatex", "latexmk"])
    args = ap.parse_args()

    pdir = paper_dir(args.paper_dir)
    tex_path = os.path.join(pdir, args.tex)
    if not os.path.exists(tex_path):
        print(f"[compile] ERROR: {tex_path} 不存在。"
              f"请用 --paper_dir 指定论文目录,或设 SGAP_PAPER_DIR 环境变量。", file=sys.stderr)
        sys.exit(1)

    print(f"[compile] paper_dir = {pdir}")
    print(f"[compile] tex       = {args.tex}")

    if args.engine == "latexmk":
        if not shutil.which("latexmk"):
            print("[compile] latexmk 未安装, 回退到 pdflatex。", file=sys.stderr)
        else:
            rc = run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", args.tex], cwd=pdir)
            sys.exit(rc)

    # pdflatex -> bibtex -> pdflatex -> pdflatex
    stem = os.path.splitext(args.tex)[0]
    rc = run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", args.tex], cwd=pdir)
    run(["bibtex", stem], cwd=pdir)
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", args.tex], cwd=pdir)
    run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", args.tex], cwd=pdir)
    print(f"[compile] done. PDF: {os.path.join(pdir, stem + '.pdf')}")


if __name__ == "__main__":
    main()
