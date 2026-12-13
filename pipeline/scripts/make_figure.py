"""Transfer heatmap: veracity accuracy of each supervised detector (TF-IDF+LR, MDFEND, ARG) on each test
generator, under three training regimes -> paper/fig_transfer.pdf (+ .png preview).

Rows = test generators (gpt-3.5 and 7-8B | >=14B), columns = regime x detector. Colour encodes error
(100 - accuracy) on a single-hue sequential ramp, so the cells a detector gets wrong stand out; every cell
carries its value, and the cells whose test generator is part of the training set are outlined.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import det_metrics as M  # noqa: E402
import wcommon as W  # noqa: E402

FONT_DIR = Path.home() / ".TinyTeX/texmf-dist/fonts/opentype/public/libertine"
GENS = [("chatgpt-3.5", "gpt-3.5-turbo"), ("llama3.1-8b", "Llama-3.1-8B"), ("qwen3-8b", "Qwen3-8B"),
        ("mistral-7b-v0.3", "Mistral-7B"), ("granite3.3-8b", "Granite-3.3"), ("falcon3-7b", "Falcon3-7B"),
        ("phi-4", "Phi-4"), ("qwen3-14b", "Qwen3-14B"), ("gemma4-26b", "Gemma-4-26B"),
        ("gpt-oss-20b", "gpt-oss-20b"), ("qwen3.6-35b", "Qwen3.6-35B"), ("qwen4-35b", "Qwen4-35B")]
SMALL = {"llama3.1-8b", "qwen3-8b", "mistral-7b-v0.3", "granite3.3-8b", "falcon3-7b"}
REGIMES = [("in", "Same generator"), ("small", "7--8B generators"), ("logo", "All other generators")]
DETS = [("tfidf_lr", "TF-IDF"), ("mdfend", "MDFEND"), ("arg", "ARG")]
# single-hue sequential ramp (reference palette blue, steps ~50 -> 700); light = correct, dark = errors
RAMP = ["#f5f9fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#ffffff"
VMAX_ERR = 16.0          # 84% accuracy and below = darkest step


def setup_fonts():
    for f in ("LinLibertine_R.otf", "LinLibertine_RB.otf", "LinBiolinum_R.otf", "LinBiolinum_RB.otf"):
        if (FONT_DIR / f).exists():
            font_manager.fontManager.addfont(str(FONT_DIR / f))
    # LaTeX text with the ACM fonts (Type 1, embedded) so the figure matches the paper
    plt.rcParams.update({"text.usetex": True, "font.family": "sans-serif", "font.size": 6.5, "text.color": INK,
                         "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{libertine}"
                                                r"\renewcommand{\familydefault}{\sfdefault}"})


def main():
    setup_fonts()
    T = {d: M.table(d) for d, _ in DETS}
    acc = {}
    for d, _ in DETS:
        t = T[d][T[d].variant == "orig"]
        for proto, _ in REGIMES:
            for g, _ in GENS:
                acc[(proto, d, g)] = 100 * t[(t.protocol == proto) & (t.test_gen == g)].acc.iloc[0]
    cmap = LinearSegmentedColormap.from_list("seq", RAMP)

    cw, ch, gap_c, gap_r = 1.0, 0.62, 0.32, 0.30      # cell width/height, gaps between groups (data units)
    pad = 0.035                                        # surface gap between cells
    xs = []
    for ri in range(len(REGIMES)):
        for di in range(len(DETS)):
            xs.append(ri * (len(DETS) * cw + gap_c) + di * cw)
    ys = []
    for i in range(len(GENS)):
        ys.append(-(i * ch + (gap_r if i >= 6 else 0)))

    fig, ax = plt.subplots(figsize=(3.33, 2.22))
    for gi, (g, _) in enumerate(GENS):
        for ci, (ri, di) in enumerate([(r, d) for r in range(3) for d in range(3)]):
            proto, det = REGIMES[ri][0], DETS[di][0]
            a = acc[(proto, det, g)]
            err = min(max(100 - a, 0), VMAX_ERR) / VMAX_ERR
            x, y = xs[ci], ys[gi]
            ax.add_patch(Rectangle((x + pad, y - ch + pad), cw - 2 * pad, ch - 2 * pad, lw=0,
                                   fc=cmap(err), zorder=1))
            ax.text(x + cw / 2, y - ch / 2, f"{a:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if err > 0.5 else INK, zorder=3)
    # outline: test generator is part of the training set (7-8B rows under the 7-8B regime)
    x0 = xs[3]
    ax.add_patch(Rectangle((x0 + pad / 2, ys[5] - ch + pad / 2), 3 * cw - pad, ys[1] - ys[5] + ch - pad,
                           fill=False, ec=INK, lw=0.7, ls=(0, (2.2, 1.4)), zorder=4))
    # headers
    top = ys[0] + 0.08
    for ri, (_, name) in enumerate(REGIMES):
        xa, xb = xs[ri * 3], xs[ri * 3 + 2] + cw
        ax.text((xa + xb) / 2, top + 0.52, name, ha="center", va="bottom", fontsize=6.6)
        ax.plot([xa + 0.05, xb - 0.05], [top + 0.47, top + 0.47], color=MUTED, lw=0.5, clip_on=False)
        for di, (_, dn) in enumerate(DETS):
            ax.text(xs[ri * 3 + di] + cw / 2, top + 0.04, dn, ha="center", va="bottom", fontsize=4.9, color=MUTED)
    for gi, (_, name) in enumerate(GENS):
        ax.text(-0.12, ys[gi] - ch / 2, name, ha="right", va="center", fontsize=6.2)
    # row-group labels
    for (a, b), lab in (((0, 5), r"gpt-3.5 \& 7--8B"), ((6, 11), r"$\geq$14B")):
        ya, yb = ys[a] - 0.04, ys[b] - ch + 0.04
        xg = -2.42
        ax.plot([xg, xg], [ya, yb], color=MUTED, lw=0.5, clip_on=False)
        ax.text(xg - 0.12, (ya + yb) / 2, lab, ha="right", va="center", rotation=90, fontsize=5.8, color=MUTED)
    ax.set_xlim(-2.78, xs[-1] + cw + 0.02)
    ax.set_ylim(ys[-1] - ch - 0.03, top + 0.98)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out = W.BASE / "paper" / "fig_transfer.pdf"
    fig.savefig(out)
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(out), str(out.with_suffix(""))],
                   check=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
