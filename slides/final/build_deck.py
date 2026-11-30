"""Final-evaluation deck (2 Dec 2026), built from results/ with the mid deck's look (slides/mid/build_deck.py: sage
content slides, deep-green title slide, Caladea titles, Carlito body, native-shape diagrams, stat blocks, italic grey
captions) and the course's Final_Project_Template: exactly 9 slides, in its order and with its section titles
(title, problem definition, overall methodology, experiments description, work done, results, analysis, positive and
negative outcomes, future plan). Under each title, the first line states the slide's claim with a number. Every
number is read from results/ (or data/ and outputs/ for counts); charts are drawn at the size they are placed.
Speaker notes give the presenter, the time and the points of each slide (7-minute talk).

Output: slides/final/final_presentation.pptx (+ .pdf with --pdf, via LibreOffice)
Run:    uv run --with python-pptx --with qrcode python slides/final/build_deck.py --pdf
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from sal.data.rebuild import speaker_from_path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
DATA = ROOT / "data"
BUILD = HERE / "build"
BUILD.mkdir(exist_ok=True)

SAGE, DEEP, KICK, INK, BODY, CAP, LIGHT = "e2f0d9", "12352a", "5c8f72", "12352a", "26332d", "6e7b74", "e4ede7"
SERIF, SANS, MONO = "Caladea", "Carlito", "Liberation Mono"
W, H = Inches(13.333), Inches(7.5)
LM = Inches(0.6)
TW = Inches(12.1)
BODY_PT = 16

cfg = pd.read_csv(RES / "tables" / "configs.csv").set_index("config")
base = pd.read_csv(RES / "baselines.csv")
ctrl = pd.read_csv(RES / "tables" / "control.csv").set_index("probe")
bsc = pd.read_csv(RES / "benchmark" / "scores.csv").set_index(["track", "probe"])
bpair = pd.read_csv(RES / "benchmark" / "paired.csv").set_index(["track", "a", "b"])
bcond = pd.read_csv(RES / "benchmark" / "checks_conditional.csv").set_index(["set", "probe"])
OFF = RES / "official"
CHK = RES / "rebuild_checks"
GEM = RES / "gemination"


def rgb(h):
    return RGBColor.from_string(h)


def bl(name, proto, prompts="all", split="test"):
    r = base[(base.baseline == name) & (base.protocol == proto) & (base.prompts == prompts) & (base.split == split)]
    return r.iloc[0]


def seedmean(c):
    v = [json.loads((d / "metrics.json").read_text())["metrics"]["test"]["recall1"]
         for d in sorted((RES / "runs").glob(f"{c}_s*")) if (d / "metrics.json").exists()]
    if not v:
        return float("nan"), 0.0, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)


def lift(track, probe):
    """Benchmark Recall@1 minus the majority location on the same test utterances, with its 95% CI."""
    if (track, probe) not in bsc.index:
        return None
    r = bsc.loc[(track, probe)]
    return r.recall1_vs_majority, r.recall1_vs_majority_lo, r.recall1_vs_majority_hi


def paired(track, a, b):
    """Benchmark paired Recall@1 difference a - b, with its 95% CI over speaker groups."""
    if (track, a, b) not in bpair.index:
        return None
    r = bpair.loc[(track, a, b)]
    return r.recall1_diff, r.recall1_lo, r.recall1_hi


def pval(p):
    return "p < .001" if p < 0.001 else f"p = {p:.2f}".replace("0.", ".")


# ------------------------------------------------------------------ slide primitives (from the mid deck)

class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = W, H
        self.n = 0

    def _slide(self, dark=False, notes=""):
        s = self.p.slides.add_slide(self.p.slide_layouts[6])
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(DEEP if dark else SAGE)
        self.n += 1
        if self.n > 1:
            self.text(s, str(self.n), W - Inches(0.9), H - Inches(0.45), Inches(0.5), Inches(0.3), size=9,
                      color=LIGHT if dark else "9aa79f", align=PP_ALIGN.RIGHT)
        return s

    @staticmethod
    def text(s, txt, x, y, w, h, size=BODY_PT, color=BODY, font=SANS, bold=False, italic=False, align=PP_ALIGN.LEFT,
             spacing=None, anchor=MSO_ANCHOR.TOP, link=None):
        tb = s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, 0)
        lines = txt if isinstance(txt, list) else [txt]
        for i, line in enumerate(lines):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = align
            r = para.add_run()
            r.text = line
            f = r.font
            f.size, f.name, f.bold, f.italic = Pt(size), font, bold, italic
            f.color.rgb = rgb(color)
            if spacing:
                r._r.get_or_add_rPr().set("spc", str(spacing))
        if link:                                           # link on the shape, so the text keeps the deck's colour
            tb.click_action.hyperlink.address = link
        return tb

    def header(self, s, kicker, title, claim=None, dark=False):
        """Kicker (small caps), the template's section title, and the slide's claim in one sentence."""
        if kicker:
            self.text(s, kicker.upper(), LM, Inches(0.38), Inches(12), Inches(0.25), size=9,
                      color=KICK if not dark else "8fb5a0", bold=True, spacing=200)
        self.text(s, title, LM, Inches(0.62), TW, Inches(0.6), size=28, color=LIGHT if dark else INK,
                  font=SERIF, bold=True)
        if claim:
            assert len(claim) <= 116, f"claim must fit one line: {claim}"
            self.text(s, claim, LM, Inches(1.2), TW, Inches(0.45), size=17.5, color=BODY, font=SERIF, italic=True)

    def bullets(self, s, items, x=LM, y=Inches(1.8), w=TW, h=Inches(4.9), size=BODY_PT, color=BODY, gap=11):
        tb = s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, 0)
        for i, it in enumerate(items):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.space_after = Pt(gap)
            para.line_spacing = 1.15
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.32))))
            pPr.set("indent", str(-Emu(Inches(0.32))))
            pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": SANS}))
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "–"}))
            r = para.add_run()
            r.text = it
            r.font.size, r.font.name = Pt(size), SANS
            r.font.color.rgb = rgb(color)
        return tb

    def image(self, s, path, x, y, w=None, h=None):
        """Place a 300-dpi chart at its native size by default, so its text keeps the point size it was drawn at."""
        if w is None and h is None:
            px_w, px_h = Image.open(path).size
            w, h = Emu(int(px_w / 300 * 914400)), Emu(int(px_h / 300 * 914400))
        pic = s.shapes.add_picture(str(path), x, y, width=w, height=h)
        if pic.left + pic.width > W - Inches(0.5) or pic.top + pic.height > Inches(6.72):
            print(f"WARNING slide {self.n}: {Path(path).name} ends at x {(pic.left + pic.width) / 914400:.2f} in, "
                  f"y {(pic.top + pic.height) / 914400:.2f} in")
        return pic

    def caption(self, s, txt, x, y, w, align=PP_ALIGN.LEFT, h=Inches(0.3)):
        self.text(s, txt, x, y, w, h, size=11.5, color=CAP, italic=True, align=align)

    def stats(self, s, items, y=Inches(1.75), best=None, x=LM, w=TW, num=38, lab=12.5):
        cw = w / len(items)
        for i, (n_, l_) in enumerate(items):
            xx = x + cw * i
            self.text(s, n_, xx, y, cw - Inches(0.2), Inches(0.8), size=num, font=SERIF, bold=True,
                      color=KICK if best == i else INK)
            self.text(s, l_, xx, y + Inches(0.07 + num / 72 * 1.25), cw - Inches(0.3), Inches(0.8), size=lab, color=CAP)

    def deflist(self, s, pairs, y=Inches(1.8), label_w=Inches(2.3), size=15, row=Inches(1.0), x=LM, w=TW):
        for k, (lab, txt) in enumerate(pairs):
            yy = y + row * k
            self.text(s, lab, x, yy, label_w, row, size=size, font=SERIF, bold=True, color=INK)
            self.text(s, txt, x + label_w + Inches(0.2), yy, w - label_w - Inches(0.2), row, size=size - 0.5)

    def save(self, path):
        self.p.save(path)


# ------------------------------------------------------------------ tables as booktabs images (from the mid deck)

def table_png(name, header, rows, col_align=None, bold_cells=(), group_rows=(), widths=None, fontsize=11,
              family="serif"):
    """Booktabs-style table rendered with matplotlib, transparent background."""
    ncol = len(header)
    widths = widths or [1.0] * ncol
    tot = sum(widths)
    nrows = len(rows) + 1
    plt.rcParams["font.family"] = family
    plt.rcParams["font.serif"] = ["Times", "Nimbus Roman", "DejaVu Serif"]
    fig, ax = plt.subplots(figsize=(0.95 * tot, 0.27 * (nrows + 0.6)))
    ax.set_axis_off()
    ax.set_xlim(0, tot)
    ax.set_ylim(nrows + 0.3, -0.3)
    xs = [sum(widths[:i]) for i in range(ncol)]
    col_align = col_align or ["left"] + ["right"] * (ncol - 1)

    def put(i, j, txt, bold=False, italic=False):
        a = col_align[j]
        x = xs[j] + (0.05 if a == "left" else widths[j] - 0.05 if a == "right" else widths[j] / 2)
        ax.text(x, i, txt, ha=a if a != "center" else "center", va="center", fontsize=fontsize,
                fontweight="bold" if bold else "normal", style="italic" if italic else "normal", color="#111111")

    for j, h_ in enumerate(header):
        put(0, j, h_, bold=True)
    for i, r in enumerate(rows, start=1):
        for j, v in enumerate(r):
            put(i, j, v, bold=(i - 1, j) in bold_cells, italic=(i - 1) in group_rows and j == 0)
    ax.plot([0, tot], [-0.45, -0.45], color="black", lw=1.2)
    ax.plot([0, tot], [0.5, 0.5], color="black", lw=0.6)
    ax.plot([0, tot], [nrows - 0.5, nrows - 0.5], color="black", lw=1.2)
    for g in group_rows:
        ax.plot([0, tot], [g + 0.5, g + 0.5], color="#999999", lw=0.4)
    out = BUILD / f"{name}.png"
    fig.savefig(out, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


def sg(x, nd=1):
    """Signed number with a true minus sign."""
    return f"{x:+.{nd}f}".replace("-", "−")


def mn(x, nd=1):
    """Number with a true minus sign."""
    return f"{x:.{nd}f}".replace("-", "−")


# ------------------------------------------------------------------ charts in the deck's colours (mid deck style)

from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

for _f in Path.home().glob("Library/Fonts/Carlito-*.ttf"):
    font_manager.fontManager.addfont(str(_f))
# two shades of one hue (ordinal pair, validated on the sage surface): speakers in training / new speakers.
# Every benchmark test speaker is new, so benchmark marks use the new-speaker shade: filled = all pictures,
# hollow = shared pictures only, the same in every chart of the deck.
SHARED, NEW, LINK = "#12352a", "#5c8f72", "#a9c3b2"


def _axes(w, h):
    plt.rcParams.update({"font.family": "Carlito", "font.size": 13})
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9aa79f")
    ax.tick_params(colors="#" + BODY, length=0, labelsize=13)
    ax.xaxis.grid(True, color="#c9d9c1", lw=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _track_legend(ax, labels):
    h = [Line2D([], [], marker="o", ls="", ms=10, markerfacecolor=fc, markeredgecolor=NEW, markeredgewidth=2,
                label=lab) for fc, lab in zip((NEW, "#" + SAGE), labels)]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=13,
              handletextpad=0.3, columnspacing=1.6, borderaxespad=0.3)


def _save(fig, name):
    out = BUILD / f"{name}.png"
    fig.savefig(out, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return out


def track_forest(name, rows, xlabel, labels, ref_label, w=8.2, h=4.7, missing="not run"):
    """The mid deck's forest plot, for the benchmark's two tracks. rows: ("#", group title) or
    (label, (est, lo, hi) on all pictures, (est, lo, hi) on shared pictures or None). Filled = all pictures (label
    right of its 95% CI), hollow = shared pictures only (label left of its CI); reference line at 0."""
    fig, ax = _axes(w, h)
    ys, y = [], 0.0
    for i, r in enumerate(rows):
        if r[0] == "#":
            y -= 0.3 if i else 0.0
            ys.append(y)
            y -= 0.8
        else:
            ys.append(y)
            y -= 1.0
    data = [r for r in rows if r[0] != "#"]
    los = [v[1] for r in data for v in r[1:] if v is not None]
    his = [v[2] for r in data for v in r[1:] if v is not None]
    pad = 0.13 * (max(his) - min(los)) + 2.5                       # room for a label beside each interval
    xmin, xmax = min(los) - pad, max(his) + pad
    dy = 0.21
    per_in = (xmax - xmin) / (0.775 * w)                           # data units per inch of the axes (default margins)
    gap = 0.012 * (xmax - xmin)

    def tw(txt):
        return 0.085 * len(txt) * per_in                           # label width in data units (12 pt Carlito)

    def lab(e):
        return "0.0" if abs(e) < 0.05 else sg(e)

    def overlaps(a, b):
        return a[0] < b[1] and b[0] < a[1]

    for yi, r in zip(ys, rows):
        if r[0] == "#":
            continue
        filled, hollow = r[1], r[2]
        # hollow (shared pictures): left of its CI, unless that would cross the reference line
        h_span = None
        if hollow is not None:
            e, lo, hi = hollow
            t = lab(e)
            if lo > 0 > lo - gap - tw(t):
                h_span, h_ha, h_x = (hi + gap, hi + gap + tw(t)), "left", hi + gap
            else:
                h_span, h_ha, h_x = (lo - gap - tw(t), lo - gap), "right", lo - gap
        # filled (all pictures): right of its CI; if that crosses 0, left of the CI when the hollow row leaves room,
        # otherwise just past the line
        if filled is not None:
            e, lo, hi = filled
            t = lab(e)
            f_x, f_ha = hi + gap, "left"
            if hi < 0 < hi + gap + tw(t):
                left = (lo - gap - tw(t), lo - gap)
                busy = [h_span, (hollow[1], hollow[2])] if hollow else [(-0.5 - tw(missing), -0.5)]
                if left[1] < 0 and not any(overlaps(left, b) for b in busy):
                    f_x, f_ha = lo - gap, "right"
                else:
                    f_x = gap
        for v, face, off in ((filled, NEW, dy), (hollow, "#" + SAGE, -dy)):
            if v is None:
                # put the label on the side of zero away from the other marker's interval, so they never collide
                right = filled is not None and (filled[1] + filled[2]) / 2 < 0
                # start after the filled point's own label when that label sits right of the line
                rx = max(0.5, f_x + tw(lab(filled[0])) + gap) if right and f_ha == "left" else 0.5
                ax.text(rx if right else -0.5, yi + off, missing, va="center", ha="left" if right else "right",
                        fontsize=12, color="#" + CAP, style="italic")
                continue
            e, lo, hi = v
            ax.plot([lo, hi], [yi + off] * 2, color=NEW, lw=2.2, solid_capstyle="round", zorder=2)
            ax.scatter([e], [yi + off], s=64, facecolor=face, edgecolor=NEW, linewidth=2, zorder=3)
            x, ha = (f_x, f_ha) if off > 0 else (h_x, h_ha)
            ax.text(x, yi + off, lab(e), va="center", ha=ha, fontsize=12, color="#" + BODY)
    ax.axvline(0, color="#" + CAP, lw=1.2, zorder=1)
    ax.text(gap, ys[0] + 0.55, ref_label, ha="left", va="bottom", fontsize=12, color="#" + CAP, style="italic")
    ax.set_xlim(xmin, xmax)
    ax.set_yticks(ys, [r[1] if r[0] == "#" else r[0] for r in rows])
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r[0] == "#":
            tick.set_fontweight("bold")
            tick.set_color(NEW)
            tick.set_fontsize(12)
    for i, (yi, r) in enumerate(zip(ys, rows)):
        if r[0] == "#" and i:
            ax.axhline(yi + 0.6, color="#c9d9c1", lw=0.8, zorder=0)
    ax.set_ylim(min(ys) - 0.75, ys[0] + 1.05)
    ax.set_xlabel(xlabel, fontsize=13, color="#" + CAP)
    _track_legend(ax, labels)
    return _save(fig, name)


def snr_chart(name, bands, pooled, w=4.35, h=2.75):
    """RQ2: Haryana / New Delhi voiceless-interval ratio in each SNR fifth (mixed model, 95% CI), one series."""
    fig, ax = _axes(w, h)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, color="#c9d9c1", lw=0.8)
    x = np.arange(len(bands))
    ink = "#" + BODY                                               # one neutral series: not a speaker or track colour
    for xi, r in zip(x, bands.itertuples()):
        ax.plot([xi, xi], [r.lo, r.hi], color=ink, lw=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([xi], [r.effect], s=64, color=ink, zorder=3, edgecolor="#" + SAGE, linewidth=1.5)
        near = abs(r.effect - 1.0) < 0.02                         # sits on the reference line: label on its side
        ax.text(xi + 0.13, (1.0 + (0.004 if r.effect >= 1 else -0.004)) if near else r.effect, f"×{r.effect:.2f}",
                va=("bottom" if r.effect >= 1 else "top") if near else "center", ha="left", fontsize=12,
                color="#" + BODY)
    ax.axhline(1.0, color="#" + CAP, lw=1.2, zorder=1)
    ax.axhline(pooled, color="#" + CAP, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(len(bands) - 0.45, pooled + 0.006, f"pooled ×{pooled:.2f}", ha="right", va="bottom", fontsize=12,
            color="#" + CAP, style="italic")
    ax.text(-0.3, 1.0 - 0.006, "no difference", ha="left", va="top", fontsize=12, color="#" + CAP,
            style="italic")
    ax.set_xticks(x, [f"{r.snr_min:.0f}–{r.snr_max:.0f}" for r in bands.itertuples()])
    ax.set_xlim(-0.4, len(bands) - 0.4)
    ax.set_ylim(0.92, max(bands.hi) + 0.03)
    ax.set_yticks([1.0, 1.1, 1.2, 1.3], ["×1.0", "×1.1", "×1.2", "×1.3"])
    ax.set_xlabel("Recording SNR, fifths of the stops (dB)", fontsize=13, color="#" + CAP)
    ax.set_ylabel("Duration ratio", fontsize=13, color="#" + CAP)
    return _save(fig, name)


def qr_png(name, url):
    import qrcode
    q = qrcode.QRCode(border=0, box_size=20, error_correction=qrcode.constants.ERROR_CORRECT_M)
    q.add_data(url)
    q.make(fit=True)
    out = BUILD / f"{name}.png"
    q.make_image(fill_color="#" + DEEP, back_color="#" + SAGE).save(out)
    return out


def _arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(1, x1, y1, x2, y2)
    c.line.color.rgb = rgb(KICK)
    c.line.width = Pt(1.5)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


def _box(d, s, txt, x, y, w, h, dashed=False, size=13):
    from pptx.enum.shapes import MSO_SHAPE
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    b.adjustments[0] = 0.12
    b.fill.solid()
    b.fill.fore_color.rgb = rgb("f6faf3")
    b.line.color.rgb = rgb("9aa79f" if dashed else KICK)
    b.line.width = Pt(1.25)
    if dashed:
        b.line.dash_style = 4                                   # dash
    b.shadow.inherit = False
    tf = b.text_frame
    tf.word_wrap = True
    for m in ("margin_left", "margin_right"):
        setattr(tf, m, Inches(0.08))
    for m in ("margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.03))
    lines = txt.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = line
        r.font.size, r.font.name = Pt(size if i == 0 else size - 1), SANS
        r.font.bold = i == 0
        r.font.color.rgb = rgb(CAP if dashed else (INK if i == 0 else BODY))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return b


# ------------------------------------------------------------------ content

def build():
    d = Deck()
    I = Inches
    splits = pd.read_parquet(DATA / "vaani_hi_rebuild" / "splits.parquet")
    meta = pd.read_parquet(DATA / "vaani_hi_rebuild" / "vaani_hi_rebuild.parquet",
                           columns=["metadata_idx", "state", "district", "pincode", "speaker", "audio_seconds"])
    prompts = pd.read_parquet(DATA / "vaani_hi_rebuild" / "prompts.parquet")
    leak = 100 * splits.loc[splits.prism == "test", "speaker"].isin(set(splits.loc[splits.prism == "train", "speaker"])).mean()
    test_spk = splits.loc[splits.speaker_split == "test", "speaker"].nunique()
    har_spk = meta.loc[meta.state == "Haryana", "speaker"].nunique()
    rq2 = pd.read_parquet(DATA / "vaani_districts" / "candidates_audio.parquet", columns=["audio_path", "state"])
    har_rq2 = rq2.loc[rq2.state == "Haryana", "audio_path"].map(speaker_from_path).nunique()
    specific = 100 * (prompts.prompt_type == "SPECIFIC").mean()
    pic = pd.read_csv(CHK / "picture_lookup.csv").set_index(["prompts", "protocol", "baseline"])
    pic_pr = pic.loc[("all", "prism", "picture lookup")].recall1
    shimla = pd.read_csv(OFF / "coordinates_audit.csv").iloc[0]
    audit = (OFF / "audit.txt").read_text()
    rel_rows = int(re.search(r"^rows (\d+)", audit, re.M)[1])
    rel_clips = int(re.search(r"distinct audio clips (\d+)", audit)[1])
    rel_pins = int(re.search(r"pincodes (\d+)", audit)[1])
    rel_states = int(re.search(r"states (\d+)", audit)[1])
    oleak = pd.read_csv(OFF / "leakage.csv").set_index("split")
    rel_dup = 100 * oleak.loc["test", "exact_audio_in_train"]
    gru_rel = seedmean("tp_w2v2_official_char_gru_prism")
    breport = (RES / "benchmark" / "report.txt").read_text()
    n_codes, n_groups = map(int, re.search(r"(\d+) codes -> (\d+) groups", breport).groups())
    n_folds = len(re.findall(r"^  all_f\d", breport, re.M))
    seeds_fold = int(bsc.loc[("all", "tp_zipa_rebuild_phone_bigram"), "seeds_per_fold"])
    n_runs = sum(1 for p in (RES / "runs").glob("*/metrics.json"))
    n_tx = {part: pq.ParquetFile(ROOT / "outputs" / "transcripts" / f"w2v2_{part}.parquet").metadata.num_rows
            for part in ("rebuild", "official", "districts")}
    mm = (GEM / "mixed_model.txt").read_text()
    voi = re.search(r"voiceless interval \(primary\).*?= x([\d.]+).*?tokens (\d+)", mm)
    pooled, n_stops = float(voi[1]), int(voi[2])
    bands = pd.read_csv(GEM / "channel_bands.csv")
    fifths = bands[bands.kind == "fifth"].reset_index(drop=True)
    gem_hi = bands[(bands.kind == "geminate") & (bands.band == "high")].iloc[0].effect
    chan = (GEM / "channel_check.txt").read_text()
    snr_h, snr_d = map(float, re.search(r"snr_db: Haryana ([\d.]+) .*?Delhi ([\d.]+)", chan).groups())
    paper_tp = float(re.search(r"\| W2V2P-LV60 \| ([\d.]+) \|", (ROOT / "docs" / "data.md").read_text())[1])
    km_tp, km_rp = map(int, re.search(r"Mean error: TP (\d+) km vs RP (\d+) km",
                                      (ROOT / "docs" / "data.md").read_text()).groups())   # PRiSM section 6.3
    readme = (ROOT / "README.md").read_text()
    drive = re.search(r"https://drive\.google\.com/[^\s)]+", readme)[0]
    repo = "https://github.com/unignoramus11/sal-project"
    ckpt = {m: json.loads((RES / "runs" / f"tp_{m}_rebuild_phone_bigram_speaker_split_s42" / "metrics.json")
                          .read_text())["metrics"]["test"] for m in ("zipa", "w2v2")}
    fus = pd.read_csv(RES / "tables" / "fusion_tp_zipa_rebuild_phone_gru_speaker_split__prosody_gru_speaker_split.csv")
    pc = pd.read_csv(RES / "tables" / "prosody_checks.csv")
    pc_all = pc[pc.subset == "all"].set_index(["seed", "comparison"])
    fus_km = pc_all.xs("fusion - transcript, km", level="comparison")["diff"]
    fus_r1 = pc_all.xs("fusion - transcript, Recall@1", level="comparison")["diff"]
    pros = cfg.loc["prosody_gru_speaker_split"]
    names = {"MadhyaPradesh": "Madhya Pradesh", "HimachalPradesh": "Himachal Pradesh"}

    # benchmark numbers used in the text
    maj_all, maj_sh = (bsc.loc[(t, "majority")].recall1 for t in ("all", "shared"))
    probes_all = bsc.loc["all"][bsc.loc["all"].kind == "probe"]
    probes_sh = bsc.loc["shared"][bsc.loc["shared"].kind == "probe"]
    best_all = probes_all.recall1_vs_majority.idxmax()
    best_sh = probes_sh.recall1_vs_majority.idxmax()
    assert (probes_sh.recall1_vs_majority_lo < 0).all(), "a probe beats the shared-picture majority: rewrite slides"
    W2, ZP = "tp_w2v2_rebuild", "tp_zipa_rebuild"
    RW, RZ = "rp_w2v2_rebuild_L24", "rp_zipa_rebuild_L7"
    big = {t: [paired(t, f"{m}_phone_bigram", f"{m}_phone_unigram") for m in (W2, ZP)] for t in ("all", "shared")}
    rp_order = {t: paired(t, f"{RW}_gru", f"{RW}_chunkshuffle") for t in ("all", "shared")}
    rp_order_p = {t: bpair.loc[(t, f"{RW}_gru", f"{RW}_chunkshuffle")].recall1_p for t in ("all", "shared")}
    rp_attn = {"w2v2": paired("all", f"{RW}_gru", f"{RW}_attn"), "zipa": paired("all", f"{RZ}_gru", f"{RZ}_attn"),
               "w2v2_sh": paired("shared", f"{RW}_gru", f"{RW}_attn")}
    tx_vs_rp = {"w2v2": paired("all", f"{W2}_phone_bigram", f"{RW}_gru"),
                "zipa": paired("all", f"{ZP}_phone_bigram", f"{RZ}_gru"),
                "w2v2_sh": paired("shared", f"{W2}_phone_bigram", f"{RW}_gru")}
    prism_cmp = paired("all", f"{W2}_char_gru", f"{RW}_attn")
    rp_null = bcond.loc[("shared", f"{RW}_gru")]
    bg_null = {m: bcond.loc[("shared", f"{m}_phone_bigram")] for m in (W2, ZP)}
    ts = json.loads((RES / "order_ablation" / "testshuffle_s42.json").read_text())
    ec_new = cfg.loc["dense_ecapa_rebuild_speaker_split", "recall1_mean"]
    ec_pr = cfg.loc["dense_ecapa_rebuild_prism", "recall1_mean"]
    ec_ctrl = ctrl.loc["dense_ecapa_rebuild_prism"]
    rp_ctrl = ctrl.loc["rp_w2v2_rebuild_L24_gru_prism"]
    att_ctrl = ctrl.loc["rp_w2v2_rebuild_L24_attn_prism"]
    l2 = cfg.loc["rp_w2v2_rebuild_L2_gru_speaker_split", "recall1_mean"]
    l24 = cfg.loc["rp_w2v2_rebuild_L24_gru_speaker_split", "recall1_mean"]
    chunk_new = cfg.loc["rp_w2v2_rebuild_L24_chunkshuffle_speaker_split", "recall1_mean"]

    # 1. Title -----------------------------------------------------------------------------------------------------
    s = d._slide(dark=True, notes=(
        "Nidhi, 0:00-0:15 (15 s).\n"
        "Good morning. We are Nidhi Vaidya and Mohit Kumar Singh. At the mid evaluation we asked this question, "
        "whether phone recognizers geolocate Hindi-belt speech by order, duration or melody. Today we answer it. "
        "It is none of the three; PRiSM's task rewards knowing the speaker and the picture."))
    d.text(s, "FINAL EVALUATION  ·  SPEECH ANALYSIS AND LINGUISTICS", LM, I(1.55), I(12), I(0.3), size=9,
           color="8fb5a0", bold=True, spacing=200)
    d.text(s, "Order, Duration, or Melody?", LM, I(2.0), I(12), I(0.9), size=42, font=SERIF, bold=True,
           color="ffffff")
    d.text(s, "Geolocating Haryanvi and Hindi-Belt Speech Rewards Knowing the Speaker and the Picture",
           LM, I(2.95), I(12), I(0.5), size=19, font=SERIF, italic=True, color=LIGHT)
    ln = s.shapes.add_connector(1, LM, I(3.8), LM + I(2.4), I(3.8))
    ln.line.color.rgb = rgb(KICK)
    d.text(s, "Mohit Kumar Singh and Nidhi Vaidya", LM, I(4.1), I(12), I(0.3), size=14, color=LIGHT)
    d.text(s, "Base paper: PRiSM, Bharadwaj et al., ACL 2026 (GEO-v, Vaani-Hi dialect geolocation)", LM,
           I(4.5), I(12), I(0.3), size=14, color=LIGHT)
    d.text(s, "Speech Analysis and Linguistics, Monsoon 2026, IIIT Hyderabad  ·  2 December 2026", LM, I(5.6),
           I(12), I(0.3), size=12, color="9fb8aa")

    # 2. Problem definition ------------------------------------------------------------------------------------------
    s = d._slide(notes=(
        "Nidhi, 0:15-0:55 (40 s).\n"
        f"- PRiSM (ACL 2026) tests phone recognizers on GEO-v, which places an utterance at one of {rel_pins} "
        f"pincodes. A BiGRU over the recognized phones misses by {km_tp} km on average, an attention probe over "
        f"hidden states by {km_rp} km, and PRiSM credits phone order for the gap without testing it.\n"
        f"- In PRiSM's split, {leak:.1f}% of test utterances have their speaker in training, and {specific:.0f}% "
        "describe a picture of the speaker's own district. A probe can win by recognising either one.\n"
        "- Our questions follow from this. RQ0 asks how much comes from speaker and picture, RQ1 whether order "
        "matters, RQ2 whether Haryana speakers lengthen consonants, and RQ3 whether intonation helps."))
    d.header(s, "Base paper: PRiSM, ACL 2026", "Problem definition",
             f"PRiSM credits phone order for a {km_rp - km_tp} km lead, but its split lets a probe win by recognising "
             "the speaker.")
    d.deflist(s, [
        ("Description", f"PRiSM's GEO-v task asks a probe on a phone recognizer to place a Vaani-Hi utterance at one "
                        f"of {rel_pins} pincodes in {rel_states} states. A BiGRU over the recognized phones "
                        f"reaches {km_tp} km mean error, an attention probe over the recognizer's hidden states "
                        f"{km_rp} km."),
        ("Motivation", f"In PRiSM's split (rebuilt with speaker codes) {leak:.1f}% of test utterances have their "
                       "speaker in training, and "
                       f"{specific:.0f}% describe a picture of the speaker's own district. A probe can score by "
                       "recognising the speaker or the picture, and only the hidden-state probe hears the voice."),
    ], y=I(1.9), label_w=I(2.1), size=16, row=I(1.2))
    d.text(s, "Objectives", LM, I(4.45), I(2.1), I(0.4), size=16, font=SERIF, bold=True, color=INK)
    obj = [("RQ0  Speakers, topic", "How much of the score comes from recognising the speaker or the picture?"),
           ("RQ1  Order", "Does phone order carry location beyond the phone inventory?"),
           ("RQ2  Duration", "Do Haryana speakers lengthen consonants, and do the recognizers write it?"),
           ("RQ3  Intonation", "Does intonation add location beyond the transcript?")]
    for k, (a, b) in enumerate(obj):
        yy = I(4.45 + 0.56 * k)
        d.text(s, a, LM + I(2.3), yy, I(2.4), I(0.5), size=15.5, bold=True, color=KICK)
        d.text(s, b, LM + I(4.75), yy, TW - I(4.75), I(0.5), size=15.5)

    # 3. Overall methodology -----------------------------------------------------------------------------------------
    s = d._slide(notes=(
        "Nidhi, 0:55-1:40 (45 s).\n"
        "- Each row is one view of the utterance and its probe. The recognizers give a phone string and hidden "
        "states, ECAPA a voice embedding, Praat pitch, voicing and intensity contours, and the channel features "
        "describe background noise and levels.\n"
        "- On hidden states we run PRiSM's attention probe, a BiGRU that sees frame order, and the same BiGRU on "
        "chunk-shuffled frames.\n"
        f"- Bottom row. PRiSM's split has {leak:.1f}% of test speakers in training and our speaker-disjoint split "
        f"none. The benchmark tests every speaker group once across {n_folds} folds, with all pictures or only the "
        "pictures every district shares. The references are the majority location and lookups by speaker ID or "
        "picture ID; none of them hears the audio.\n"
        "HANDOVER: 'Mohit built the data and the benchmark; he will describe them.'"))
    d.header(s, "Probes, references and splits", "Overall Methodology",
             f"Each probe is scored on 3 splits, from {leak:.1f}% of test speakers seen in training to none.")
    ys, rh = [1.85, 2.5, 3.15, 3.8, 4.45], 0.55
    mid = [I(y + rh / 2) for y in ys]
    top_all, bot_all = ys[0], ys[-1] + rh
    cx = [0.6, 2.2, 4.6, 6.8, 10.95]                               # columns: audio, encoder, view, probe, location
    _box(d, s, "Utterance\naudio", I(cx[0]), I(top_all), I(1.3), I(bot_all - top_all))
    for txt, r0, r1 in [("Phone recognizer\nW2V2 · ZIPA", 0, 2), ("Voice encoder\nECAPA-TDNN", 2, 3),
                        ("Praat\nF0 · voicing · intensity", 3, 4), ("Channel features\nnoise floor · levels", 4, 5)]:
        top, bot = ys[r0], ys[r1 - 1] + rh
        _box(d, s, txt, I(cx[1]), I(top), I(2.1), I(bot - top))
        _arrow(s, I(cx[0] + 1.3), I((top + bot) / 2), I(cx[1]), I((top + bot) / 2))
    reps = ["Phone string", "Hidden states", "Voice embedding", "Contours, 100 per s", "Channel vector"]
    probes = ["Transcript probes\nunigram, bigram bags · BiGRU · shuffled BiGRU",
              "Hidden-state probes\nPRiSM's attention · BiGRU · chunk-shuffled BiGRU",
              "Voice probe\nMLP", "Prosody probes\nstatistics · contour BiGRU · late fusion",
              "Channel probe\nMLP; its guesses set the channel-matched null"]
    for k, (rep, pt) in enumerate(zip(reps, probes)):
        _box(d, s, rep, I(cx[2]), I(ys[k]), I(1.9), I(rh))
        _box(d, s, pt, I(cx[3]), I(ys[k]), I(3.85), I(rh), size=13)
        _arrow(s, I(cx[1] + 2.1), mid[k], I(cx[2]), mid[k])
        _arrow(s, I(cx[2] + 1.9), mid[k], I(cx[3]), mid[k])
        _arrow(s, I(cx[3] + 3.85), mid[k], I(cx[4]), mid[k])
    _box(d, s, "Location\nlatitude, longitude", I(cx[4]), I(top_all), I(1.75), I(bot_all - top_all))
    ey, eh = 5.45, 0.95
    d.text(s, "SCORED ON", LM, I(ey + eh / 2 - 0.1), I(1.4), I(0.25), size=9, color=KICK, bold=True, spacing=150)
    evals = [("PRiSM's split", f"random within pincode;\n{leak:.1f}% of test speakers in training"),
             ("New speakers", f"speaker-disjoint split;\n{test_spk} test speakers"),
             ("Benchmark", f"{n_folds} folds, {n_groups:,} speaker groups;\nall pictures or shared only"),
             ("References and nulls", "majority, speaker-ID, picture-ID;\nshuffled, channel-matched")]
    bw, gap = 2.47, 0.16
    for k, (a, b) in enumerate(evals):
        _box(d, s, f"{a}\n{b}", I(cx[1] + k * (bw + gap)), I(ey), I(bw), I(eh), size=13)
    d.caption(s, "Recall@1 is the share of test utterances placed at the right pincode; we also report mean km and the "
                 "lift over the majority location, with 95% CIs over speakers or speaker groups.", LM, I(6.62), I(12.1))

    # 4. Experiments description -------------------------------------------------------------------------------------
    w2 = pd.read_parquet(ROOT / "outputs" / "transcripts" / "w2v2_rebuild.parquet", columns=["metadata_idx", "processed_transcript"])
    zp = pd.read_parquet(ROOT / "outputs" / "transcripts" / "zipa_rebuild.parquet", columns=["metadata_idx", "processed_transcript"])
    smp = (meta.merge(prompts, on="metadata_idx").merge(w2, on="metadata_idx")
               .merge(zp, on="metadata_idx", suffixes=("_w", "_z")).set_index("metadata_idx"))
    rows_s = []
    for idx in (9, 4391, 17440):                         # three real utterances, picked for clean recognizer output
        r = smp.loc[idx]
        rows_s += [[f"{r.district}, {names.get(r.state, r.state)}",
                    "own district" if r.prompt_type == "SPECIFIC" else "shared", "W2V2", r.processed_transcript_w[:20] + "…"],
                   ["", "", "ZIPA", r.processed_transcript_z[:20] + "…"]]
    t_samples = table_png("db_samples", ["District, state", "Picture", "Model", "Recognized phones (start)"], rows_s,
                          col_align=["left"] * 4, widths=[2.25, 1.3, 0.75, 2.45], fontsize=13, family="Carlito")
    s = d._slide(notes=(
        "Mohit, 1:40-2:20 (40 s).\n"
        f"- Vaani-Hi is picture-description speech. I rebuilt it with PRiSM's selection code and got {len(meta):,} "
        f"utterances from {meta.speaker.nunique():,} speaker codes. The codes come from the file names and let us "
        "hold speakers out; PRiSM's release has no speaker IDs.\n"
        f"- PRiSM's release has {rel_rows:,} rows but only {rel_clips:,} distinct recordings. For RQ2 we use "
        "separate Vaani audio from three Haryana districts and New Delhi.\n"
        "- In the samples, the picture column is the topic, and the phone strings are what a transcript probe sees.\n"
        "- On the right, each research question with its experiments and, in brackets, its metric."))
    d.header(s, "Database · samples · experiments and metrics", "Experiments description",
             f"Our rebuild of Vaani-Hi has {len(meta):,} utterances from {meta.speaker.nunique():,} speakers, each "
             "with a speaker code.")
    xl, wl = LM, I(6.1)
    d.text(s, "Database", xl, I(1.8), wl, I(0.35), size=16, font=SERIF, bold=True, color=INK)
    d.bullets(s, [
        "Speakers describe a picture; 16 kHz clips up to 20 s, each with a pincode.",
        f"The rebuild has {meta.audio_seconds.sum() / 3600:.1f} h at {meta.pincode.nunique()} pincodes in "
        f"{meta.state.nunique()} states, from PRiSM's code.",
        f"PRiSM's release has {rel_rows:,} rows but {rel_clips:,} distinct recordings.",
        f"RQ2 adds {n_tx['districts']:,} utterances from 3 Haryana districts and New Delhi.",
    ], x=xl, y=I(2.2), w=wl, h=I(1.6), size=14, gap=3)
    d.text(s, "Samples", xl, I(3.8), wl, I(0.35), size=16, font=SERIF, bold=True, color=INK)
    im = d.image(s, t_samples, xl, I(4.2), w=wl)
    d.caption(s, "Three rebuild utterances, their picture and the start of each recognizer's phone string.",
              xl, im.top + im.height + I(0.1), wl)
    xr = I(7.15)
    wr = W - xr - I(0.6)
    d.text(s, "Experiments and metrics", xr, I(1.8), wr, I(0.35), size=16, font=SERIF, bold=True, color=INK)
    exps = [("RQ0  Speakers, topic", "Speaker-ID and picture-ID lookups, voice probe, control task; every probe on "
                                     "both splits and the benchmark.  [Recall@1, km, lift]"),
            ("RQ1  Order", "Bigram vs unigram bags; BiGRU vs shuffled BiGRU on phones and on hidden-state frames.  "
                           "[paired Recall@1 difference]"),
            ("RQ2  Duration", "Voiceless-stop duration in Praat, Haryana vs New Delhi, by recording SNR.  "
                              "[duration ratio, mixed model]"),
            ("RQ3  Intonation", "Contour BiGRU, alone and fused with transcripts.  [Recall@1, km]"),
            ("Nulls", "Predictions shuffled across speaker groups, or only among groups with the same channel "
                      "guess.  [p, Holm]")]
    for k, ((a, b), y0) in enumerate(zip(exps, (2.22, 3.12, 4.02, 4.92, 5.57))):
        yy = I(y0)
        d.text(s, a, xr, yy, wr, I(0.3), size=14, bold=True, color=KICK)
        d.text(s, b, xr, yy + I(0.28), wr, I(0.6), size=14)

    # 5. Work done ------------------------------------------------------------------------------------------------------
    n_rp = sum(1 for p in (RES / "runs").glob("rp_*/metrics.json"))
    s = d._slide(notes=(
        "Mohit, 2:20-2:40 (20 s), then Nidhi, 2:40-2:55 (15 s).\n"
        f"MOHIT: In the top row, {sum(n_tx.values()):,} utterances went through both recognizers, we trained "
        f"{n_runs:,} probe runs and measured {n_stops:,} voiceless stops, and PRiSM's probe reproduces on its own "
        f"release, {gru_rel[0]:.1f} against the published {paper_tp:.1f}. My part was the data, the release audit, the "
        "benchmark, the transcript and voice probes, the scoring with its nulls, and the duration study.\n"
        f"NIDHI: I verified the rebuild, extracted the W2V2 and ZIPA hidden states, and ran all {n_rp} hidden-state "
        "probe runs, the speaker control, the test-time order ablation, and the prosody BiGRU with its fusion. "
        "We have not hand-checked the stop landmarks or run ZIPA hidden states on shared pictures."))
    d.header(s, "Built, run and checked", "Work Done",
             f"We trained {n_runs:,} probe runs and reproduced PRiSM's transcript probe on its release "
             f"({gru_rel[0]:.1f} vs {paper_tp:.1f}).")
    d.stats(s, [(f"{sum(n_tx.values()):,}", "utterances transcribed by both\nphone recognizers"),
                (f"{n_runs:,}", f"trained probe runs, {n_rp} of them\non hidden states"),
                (f"{n_stops:,}", "voiceless stops found by forced\nalignment and measured in Praat"),
                (f"{gru_rel[0]:.1f}", f"PRiSM's probe on its release,\n{gru_rel[2]} seeds (paper {paper_tp:.1f})")],
            y=I(1.8), num=34, lab=13)
    who = [("Mohit Kumar Singh", [
                f"Rebuilt Vaani-Hi, made both splits, merged {n_codes:,} speaker codes into {n_groups:,} groups, "
                f"built the {n_folds}-fold benchmark.",
                f"Audited PRiSM's release ({rel_dup:.1f}% of test rows in training, Shimla "
                f"{shimla.km_from_valid_median:.0f} km off) and corrected it.",
                "Transcribed every dataset with both recognizers; ran the transcript, voice, channel and prosody-"
                "statistics probes, lookups and MDL.",
                "Scoring with CIs and nulls; RQ2 duration study; checkpoints and test set."]),
           ("Nidhi Vaidya", [
                "Verified the rebuild bit for bit.",
                "Extracted W2V2 and ZIPA hidden states on the Ada cluster and ran the layer sweep.",
                f"Ran all {n_rp} hidden-state probe runs (attention, BiGRU, chunk-shuffled) and the speaker "
                "control task.",
                "Added the test-time order ablation; trained the prosody BiGRU and its fusion (RQ3); analysed "
                "syllables in recognizer output (RQ2)."])]
    for k, (name, items) in enumerate(who):
        x0 = LM + I(6.2) * k
        d.text(s, name, x0, I(3.4), I(5.9), I(0.35), size=16, font=SERIF, bold=True, color=INK)
        d.bullets(s, items, x=x0, y=I(3.82), w=I(5.85), h=I(2.4), size=13.5, gap=4)
    d.deflist(s, [("Not done", "Hand check of the stop landmarks on a sample; ZIPA hidden states on shared pictures; "
                               "BiGRU probes on layers other than W2V2 layers 2 and 24 and ZIPA's last.")],
              y=I(6.3), label_w=I(1.3), size=14, row=I(0.6))

    # 6. Results ----------------------------------------------------------------------------------------------------------
    rows6 = [("#", "LOOKUP AND VOICE"),
             ("Picture-ID lookup", lift("all", "picture lookup"), lift("shared", "picture lookup")),
             ("Voice embedding (ECAPA)", lift("all", "dense_ecapa_rebuild"), lift("shared", "dense_ecapa_rebuild")),
             ("#", "TRANSCRIPT PROBES"),
             ("PRiSM's BiGRU, W2V2 characters", lift("all", f"{W2}_char_gru"), lift("shared", f"{W2}_char_gru")),
             ("Phone bigrams, W2V2", lift("all", f"{W2}_phone_bigram"), lift("shared", f"{W2}_phone_bigram")),
             ("Phone bigrams, ZIPA", lift("all", f"{ZP}_phone_bigram"), lift("shared", f"{ZP}_phone_bigram")),
             ("#", "HIDDEN-STATE PROBES"),
             ("PRiSM's attention, W2V2", lift("all", f"{RW}_attn"), lift("shared", f"{RW}_attn")),
             ("BiGRU, W2V2", lift("all", f"{RW}_gru"), lift("shared", f"{RW}_gru")),
             ("PRiSM's attention, ZIPA", lift("all", f"{RZ}_attn"), lift("shared", f"{RZ}_attn")),
             ("BiGRU, ZIPA", lift("all", f"{RZ}_gru"), lift("shared", f"{RZ}_gru"))]
    c6 = track_forest("chart_benchmark", rows6, "Recall@1 above the majority location (points, 95% CI)",
                      ("all pictures", "shared pictures only"),
                      "majority", w=5.9, h=4.7, missing="shared: not run")
    s = d._slide(notes=(
        "Mohit, 2:55-3:50 (55 s). RQ0.\n"
        f"- Left, PRiSM's split. A lookup that knows only the speaker ID scores {bl('speaker_lookup', 'prism').recall1:.1f} "
        f"Recall@1, and the picture ID alone {pic_pr:.1f}. The voice embedding scores {ec_pr:.1f}, and {ec_new:.1f} on "
        f"new speakers, where the majority gets {bl('majority', 'speaker_split').recall1:.1f}. With every speaker given "
        f"another speaker's location it still scores {ec_ctrl.control_recall1:.1f} against a control majority of "
        f"{ec_ctrl.control_majority:.1f}, so it has memorised the speakers.\n"
        f"- Right, our benchmark, where every test speaker is new. Filled dots use all pictures; the best probe, a BiGRU "
        f"over ZIPA hidden states, is {lift('all', best_all)[0]:.1f} points above the majority. Hollow dots use only "
        "shared pictures, and every interval reaches zero or below.\n"
        f"- The picture lookup shows the topic effect, {lift('all', 'picture lookup')[0]:.1f} points above the majority "
        f"with all pictures and {-lift('shared', 'picture lookup')[0]:.1f} below it with shared ones."))
    d.header(s, "RQ0 speakers and topic", "Results",
             f"Speaker ID alone scores {bl('speaker_lookup', 'prism').recall1:.1f} on PRiSM's split; on new speakers "
             "and shared pictures no probe beats the majority.")
    d.text(s, "PRISM'S SPLIT, RECALL@1", LM, I(1.8), I(3.6), I(0.25), size=9, color=KICK, bold=True, spacing=150)
    for k, (num, lab) in enumerate([
            (f"{bl('speaker_lookup', 'prism').recall1:.1f}", "speaker-ID lookup, no audio"),
            (f"{pic_pr:.1f}", "picture-ID lookup, no audio"),
            (f"{ec_pr:.1f}", f"voice embedding (ECAPA); {ec_new:.1f} on new\nspeakers (majority "
                             f"{bl('majority', 'speaker_split').recall1:.1f})"),
            (f"{bl('majority', 'prism').recall1:.1f}", "majority location")]):
        yy = I(2.15 + 1.12 * k)
        d.text(s, num, LM, yy, I(3.6), I(0.55), size=30, font=SERIF, bold=True, color=INK)
        d.text(s, lab, LM, yy + I(0.55), I(3.6), I(0.5), size=12.5, color=CAP)
    d.text(s, "BENCHMARK, EVERY TEST SPEAKER NEW", I(4.55), I(1.8), I(6), I(0.25), size=9, color=KICK, bold=True,
           spacing=150)
    im = d.image(s, c6, I(4.55), I(1.95))
    d.caption(s, f"Figure 1. Recall@1 minus the majority location on the same test utterances (majority {maj_all:.1f} "
                 f"on all pictures, {maj_sh:.1f} on shared pictures); {n_folds} folds over speaker groups, {seeds_fold} "
                 "seeds per fold, 95% CI over speaker groups. Hidden states are W2V2 layer 24 and ZIPA's last layer.",
              LM, I(6.75), I(12.1))

    # 7. Analysis --------------------------------------------------------------------------------------------------------
    def both(a, b):
        return paired("all", a, b), paired("shared", a, b)
    rows7 = [("#", "PHONE OR FRAME ORDER"),
             ("Bigram − unigram, W2V2", *both(f"{W2}_phone_bigram", f"{W2}_phone_unigram")),
             ("Bigram − unigram, ZIPA", *both(f"{ZP}_phone_bigram", f"{ZP}_phone_unigram")),
             ("BiGRU − shuffled, W2V2 phones", *both(f"{W2}_phone_gru", f"{W2}_phone_shuffle")),
             ("BiGRU − shuffled, ZIPA phones", *both(f"{ZP}_phone_gru", f"{ZP}_phone_shuffle")),
             ("BiGRU − chunk-shuffled, W2V2 frames", *both(f"{RW}_gru", f"{RW}_chunkshuffle")),
             ("#", "PROBE ON THE SAME HIDDEN STATES"),
             ("BiGRU − PRiSM's attention, W2V2", *both(f"{RW}_gru", f"{RW}_attn")),
             ("BiGRU − PRiSM's attention, ZIPA", *both(f"{RZ}_gru", f"{RZ}_attn")),
             ("#", "TRANSCRIPTS VS HIDDEN STATES, SAME RECOGNIZER"),
             ("Bigrams − hidden BiGRU, W2V2", *both(f"{W2}_phone_bigram", f"{RW}_gru")),
             ("Bigrams − hidden BiGRU, ZIPA", *both(f"{ZP}_phone_bigram", f"{RZ}_gru"))]
    c7 = track_forest("chart_paired", rows7, "Recall@1 difference, first minus second (points, 95% CI)",
                      ("all pictures", "shared pictures only"), "no difference", w=4.75, h=4.7, missing="shared: not run")
    c7b = snr_chart("chart_snr", fifths, pooled)
    s = d._slide(notes=(
        "Mohit, 3:50-4:10 (20 s); Nidhi, 4:10-4:55 (45 s); Mohit, 4:55-5:15 (20 s).\n"
        "MOHIT (top four rows): Each row is one probe minus another on the same test utterances. Bigrams beat "
        f"unigrams by {big['all'][0][0]:.1f} and {big['all'][1][0]:.1f} points with all pictures and by only "
        f"{big['shared'][0][0]:.1f} and {big['shared'][1][0]:.1f} with shared pictures, so the bigram gain tracks the "
        "topic. With shared pictures the shuffled BiGRU even beats the ordered one. HANDOVER: 'Nidhi ran the "
        "hidden-state probes.'\n"
        f"NIDHI (hidden-state rows): On hidden states the BiGRU beats its chunk-shuffled copy by "
        f"{rp_order['all'][0]:.1f} points ({pval(rp_order_p['all'])}). Shuffling frames only at test time drops it from "
        f"{ts['original']['recall1']:.1f} to {ts['shuffle_20ms']['recall1']:.1f}, but a BiGRU trained on chunk-shuffled "
        f"frames scores {chunk_new:.1f} against {l24:.1f}, so that drop comes from mismatched input. PRiSM's gap comes "
        f"from its probe. A BiGRU over the same hidden states beats PRiSM's attention probe by {rp_attn['w2v2'][0]:.1f} "
        f"points for W2V2 and {rp_attn['zipa'][0]:.1f} for ZIPA, and then beats the best transcript probe of the same "
        f"recognizer by {-tx_vs_rp['w2v2'][0]:.1f} and {-tx_vs_rp['zipa'][0]:.1f}. On the control task neither "
        f"hidden-state probe memorises speakers ({rp_ctrl.control_recall1:.1f} and {att_ctrl.control_recall1:.1f} "
        f"against a control majority of {rp_ctrl.control_majority:.1f}). HANDOVER: 'Mohit measured the durations.'\n"
        f"MOHIT (right): Pooled, Haryana stops are {pooled:.2f} times as long as New Delhi ones, but the ratio falls "
        f"from {fifths.effect.iloc[0]:.2f} in the noisiest fifth of recordings to {fifths.effect.iloc[-1]:.2f} in the "
        f"cleanest. In the cleanest third, lexical geminates still measure {gem_hi:.2f} times single stops."))
    d.header(s, "RQ1 order · PRiSM's comparison · RQ2 duration", "Analysis",
             f"With the picture fixed order adds nothing measurable; a hidden-state BiGRU beats PRiSM's attention by "
             f"{rp_attn['w2v2'][0]:.1f} points.")
    d.text(s, "BENCHMARK, PAIRED ON THE SAME TEST UTTERANCES", LM, I(1.8), I(7), I(0.25), size=9, color=KICK,
           bold=True, spacing=150)
    im = d.image(s, c7, LM, I(1.95))
    xr = I(8.65)
    d.text(s, "RQ2, HARYANA ÷ NEW DELHI STOP DURATION", xr, I(1.8), I(4.3), I(0.25), size=9, color=KICK, bold=True,
           spacing=150)
    im2 = d.image(s, c7b, xr, I(2.15))
    d.bullets(s, [
        f"Haryana recordings are noisier (median SNR {snr_h:.1f} vs {snr_d:.1f} dB).",
        f"In the cleanest third, lexical geminates still measure ×{gem_hi:.2f} the length of single stops.",
    ], x=xr, y=im2.top + im2.height + I(0.2), w=W - xr - I(0.5), h=I(1.6), size=14, gap=6)
    d.caption(s, f"Figure 2. Left: paired on the same test utterances, {n_folds} benchmark folds, 95% CI over speaker "
                 f"groups. Right: mixed-model ratio with 95% CI, {n_stops:,} single voiceless stops.",
              LM, I(6.8), I(12.1))

    # 8. Positive and negative outcomes ------------------------------------------------------------------------------------
    s = d._slide(notes=(
        "Mohit, 5:15-5:45 (30 s); Nidhi, 5:45-6:15 (30 s).\n"
        f"MOHIT: PRiSM's number reproduces on its own release, {gru_rel[0]:.1f} against {paper_tp:.1f}, and our ZIPA checkpoint, "
        "benchmark and test set are public. On the other side, no probe beats the "
        f"{maj_sh:.1f} majority on shared pictures, order adds nothing there, and the Haryana lengthening disappears in "
        "clean recordings. HANDOVER: 'Nidhi.'\n"
        f"NIDHI: On shared pictures the hidden-state BiGRU beats a null that keeps the recording channel, "
        f"{rp_null.group_recall1:.1f} against {rp_null.null_group_recall1:.1f}, so some location signal goes beyond "
        f"the channel, and the BiGRU reads hidden states {rp_attn['w2v2'][0]:.1f} points better than PRiSM's attention "
        f"probe. The prosody BiGRU gets {pros.recall1_mean:.1f} on new speakers against a majority of "
        f"{bl('majority', 'speaker_split').recall1:.1f}; fused with a transcript probe it cuts {-fus_km.mean():.0f} km "
        f"on average over {len(fus_km)} seeds and never raises Recall@1. Our main limits are the {har_spk} Haryana "
        "speakers in Vaani-Hi and the speakers on PRiSM's release, which we estimated from voices.\n"
        "HANDOVER: 'Mohit will close.'"))
    d.header(s, "What held and what did not", "Detailed discussion on positive and negative outcomes",
             f"On shared pictures no probe beats the {maj_sh:.1f} majority; a hidden-state BiGRU beats a "
             "channel-matched null.")
    pos = [(f"{gru_rel[0]:.1f}", f"PRiSM's transcript probe reproduced on its own release, {gru_rel[2]} seeds "
                                 f"(paper {paper_tp:.1f})."),
           (f"{ckpt['zipa']['recall1']:.1f}", f"Released ZIPA bigram checkpoint on the new-speaker test set "
                                              f"({ckpt['zipa']['mean_km']:.0f} km), with the benchmark and test set."),
           (f"{rp_null.group_recall1:.1f} vs {rp_null.null_group_recall1:.1f}",
            f"Hidden-state BiGRU vs a null that keeps the recording channel, on shared pictures (Recall@1 averaged "
            f"over speaker groups, {pval(rp_null.p_recall1)})."),
           (sg(rp_attn["w2v2"][0]), f"BiGRU over W2V2 hidden states vs PRiSM's attention probe (ZIPA "
                                    f"{sg(rp_attn['zipa'][0])}); neither memorises speakers on the control task.")]
    best_sh_name = {f"{ZP}_phone_shuffle": "ZIPA shuffled-phone BiGRU", f"{ZP}_phone_bigram": "ZIPA phone bigrams",
                    f"{W2}_phone_shuffle": "W2V2 shuffled-phone BiGRU"}[best_sh]
    neg = [(sg(lift("shared", best_sh)[0]), f"Best lift on shared pictures ({best_sh_name}); every probe's 95% CI "
                                            "reaches zero or below."),
           (f"{sg(big['shared'][0][0])}, {sg(big['shared'][1][0])}",
            f"Bigram gain over unigrams on shared pictures (W2V2, ZIPA), vs {sg(big['all'][0][0])} and "
            f"{sg(big['all'][1][0])} with all pictures."),
           (f"×{fifths.effect.iloc[-1]:.2f}", f"Haryana ÷ New Delhi stop duration in the cleanest SNR fifth "
                                              f"(×{fifths.effect.iloc[0]:.2f} in the noisiest)."),
           (f"{pros.recall1_mean:.1f}", f"Prosody BiGRU on new speakers (majority "
                                        f"{bl('majority', 'speaker_split').recall1:.1f}); fused, it cuts {-fus_km.mean():.0f} km, "
                                        f"and its Recall@1 is lower in all {len(fus_r1)} seeds.")]
    assert (fus_r1 < 0).all()
    for col, (head, items) in enumerate((("Positive", pos), ("Negative", neg))):
        x0 = LM + I(6.25) * col
        d.text(s, head, x0, I(1.9), I(5.8), I(0.4), size=17, font=SERIF, bold=True, color=INK)
        for k, (num, txt) in enumerate(items):
            yy = I(2.4 + 0.95 * k)
            d.text(s, num, x0, yy, I(1.75), I(0.6), size=21, font=SERIF, bold=True, color=KICK if col == 0 else INK)
            d.text(s, txt, x0 + I(1.85), yy + I(0.02), I(3.95), I(0.85), size=13.5)
    d.deflist(s, [("Limits", f"{har_spk} Haryana speakers in Vaani-Hi; speakers on PRiSM's release estimated from "
                             f"voices; {seeds_fold} seeds per benchmark fold; stop landmarks found automatically.")],
              y=I(6.3), label_w=I(1.1), size=14, row=I(0.6))

    # 9. Future plan ---------------------------------------------------------------------------------------------------------
    q1, q2 = qr_png("qr_repo", repo), qr_png("qr_drive", drive)
    s = d._slide(notes=(
        "Mohit, 6:15-6:50 (35 s).\n"
        f"- First, more Haryana speakers. Vaani-Hi has {har_spk}; our RQ2 audio has {har_rq2:,} Haryana speaker codes "
        "that could join the benchmark.\n"
        "- Then a hand check of the stop landmarks, more hidden-state layers with the channel-matched null, and the "
        "benchmark offered to PRiSM's authors.\n"
        "- The code, data recipe, checkpoints and test set are public; the QR codes link to them.\n"
        "Close: 'Geolocating this speech rewards knowing the speaker and the picture, not order, duration or melody. "
        "Thank you; we are happy to take questions.'"))
    d.header(s, "Next steps · code and data", "Future Plan",
             f"Vaani-Hi has {har_spk} Haryana speakers, too few to test a Haryana effect on new speakers.")
    d.deflist(s, [
        ("Haryana speakers", f"Our RQ2 audio has {har_rq2:,} Haryana speaker codes against {har_spk} in Vaani-Hi; add "
                             "them to the benchmark so a Haryana effect is tested on new speakers."),
        ("Hand checks", "Mark stop closures and bursts by hand on a sample, blind to region, and compare them with "
                        "the automatic landmarks."),
        ("Layers", f"W2V2 layer 2 scores {l2:.1f} Recall@1 on new speakers vs {l24:.1f} at layer 24; run it with the "
                   "channel-matched null, and ZIPA hidden states on shared pictures."),
        ("Benchmark", "Offer the speaker-group folds, the shared-picture track and the nulls to PRiSM's authors as a "
                      "GEO-v split."),
    ], y=I(1.85), label_w=I(2.2), size=15, row=I(0.74), w=I(12.1))
    for k, (qr, head, url, sub) in enumerate([
            (q1, "Code, data recipe, checkpoints", repo, ["github.com/unignoramus11/sal-project"]),
            (q2, f"Test set, {test_spk} new speakers", drive, ["drive.google.com/drive/folders/",
                                                               drive.rsplit("/", 1)[1]])]):
        x0 = LM + I(6.15) * k
        d.image(s, qr, x0, I(5.2), w=I(1.4), h=I(1.4)).click_action.hyperlink.address = url
        d.text(s, head, x0 + I(1.6), I(5.3), I(4.4), I(0.35), size=15, font=SERIF, bold=True, color=INK)
        d.text(s, sub, x0 + I(1.6), I(5.72), I(4.4), I(0.6), size=13, color=KICK, link=url)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    args = ap.parse_args()
    out = HERE / "final_presentation.pptx"
    deck = build()
    assert deck.n == 9, f"the template has 9 slides, the deck {deck.n}"
    deck.save(out)
    print("wrote", out)
    if args.pdf:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(HERE), str(out)], check=True,
                       capture_output=True)
        print("wrote", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
