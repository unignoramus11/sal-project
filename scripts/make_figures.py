"""Figures for the report and slides, generated only from results/ (PDF + PNG in results/figures/).

fig_probes      per probe family (seed ensemble, 95% speaker-bootstrap CI), PRiSM's random split (blue circles)
                and the speaker-disjoint split (orange squares): Recall@1 above the majority baseline and km
                below the best constant location, on the same utterances; open marker: trained and tested on
                shared pictures only, against that subset's own baselines.
fig_dpr_<model> doubled-phone rate by state with 95% speaker-bootstrap CIs, Haryana labelled.
fig_lookups    rebuilt Vaani-Hi: test Recall@1 of lookups and probes, with test speakers in training (PRiSM's split)
               and on new speakers; drawn at full page width for the report.
fig_order      Recall@1 gain from phone order (BiGRU vs shuffled BiGRU, bigram vs unigram bags) with seen and new
               speakers, on the release and the rebuild, paired 95% CIs; drawn at column width.
fig_benchmark  cross-validated benchmark: Recall@1 lift over the majority with 95% CIs per probe, all pictures
               (filled) and shared pictures only (hollow); every test speaker is new; column width.
Run: uv run python scripts/make_figures.py
"""
import os
import re

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")   # fixed PDF creation date: same figure, same bytes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sal.paths import RESULTS

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e3e0"
out = RESULTS / "figures"
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42})   # TrueType, not Type 3

PRETTY = {
    "dense_ecapa_rebuild": "Speaker embedding (ECAPA)", "dense_prosody_rebuild": "Prosody statistics (pooled)",
    "phone_unigram": "TP phone unigrams", "char_unigram": "TP char unigrams",
    "phone_bigram": "TP phone bigrams", "char_bigram": "TP char bigrams",
    "char_gru": "TP-GRU, characters (PRiSM)", "phone_gru": "TP-GRU, phones", "phone_shuffle": "TP-GRU, shuffled phones",
}


def family(cfg: str) -> tuple[str, str, bool] | None:
    generic = cfg.endswith("_generic")
    c = cfg.removesuffix("_generic")
    m = re.match(r"(.+)_(prism|speaker_split)$", c)
    if not m:
        return None
    base, proto = m.groups()
    label = base
    tp = re.match(r"tp_(\w+?)_rebuild_(\w+)$", base)
    if tp:
        label = f"{PRETTY.get(tp.group(2), tp.group(2))} [{tp.group(1).upper()}]"
    elif base in PRETTY:
        label = PRETTY[base]
    elif base.startswith("rp_"):
        label = base.replace("rp_", "RP ").replace("_rebuild", "")
    elif base.startswith("prosody"):
        label = "Prosody BiGRU"
    return label, proto, generic


def fig_probes():
    """Two panels on a common reference, so the full test set and the shared-picture subset (whose location prior
    differs) are comparable: Recall@1 above the majority baseline, and km below the best constant location, both
    on the same test utterances (seed ensemble, 95% speaker-bootstrap CI)."""
    t = pd.read_csv(RESULTS / "tables" / "configs.csv")
    t[["label", "proto", "generic"]] = t["config"].apply(lambda c: pd.Series(family(c) or (None, None, None)))
    t = t.dropna(subset=["label"])
    main = t[~t["generic"].astype(bool)]
    labels = sorted(main["label"].unique(), key=lambda x: -main[main.label == x]["lift_recall1"].max())
    panels = [("lift_recall1", "lift_recall1_lo", "lift_recall1_hi", "generic_lift_recall1",
               "Recall@1 above majority (points)"),
              ("km_gain", "km_gain_lo", "km_gain_hi", "generic_km_gain", "km better than best constant")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 0.28 * len(labels) + 0.8), sharey=True)
    for ax, (col, lo, hi, _, xlabel) in zip(axes, panels, strict=True):
        for i, lab in enumerate(labels):
            for proto, color, marker, dy in (("prism", BLUE, "o", -0.14), ("speaker_split", ORANGE, "s", 0.14)):
                r = main[(main.label == lab) & (main.proto == proto)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.errorbar(r[col], i + dy, xerr=[[r[col] - r[lo]], [r[hi] - r[col]]], fmt=marker, ms=4, color=color,
                            ecolor=color, elinewidth=1, capsize=0, zorder=3)
                g = t[(t.label == lab) & (t.proto == proto) & t["generic"].astype(bool)]
                if not g.empty:                    # trained and tested on shared pictures, own baselines
                    ax.plot(g.iloc[0][col], i + dy, marker, ms=4, mfc="white", mec=color, mew=1, zorder=4)
        ax.axvline(0, color=INK2, lw=0.8, ls="--", zorder=1)
        ax.set_xlabel(xlabel)
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels) - 0.5, -0.6)
    h = [plt.Line2D([], [], marker="o", color=BLUE, ls="", ms=4, label="random split (PRiSM)"),
         plt.Line2D([], [], marker="s", color=ORANGE, ls="", ms=4, label="speaker-disjoint"),
         plt.Line2D([], [], marker="o", mfc="white", mec=INK2, ls="", ms=4, label="trained and tested on shared pictures")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.2,
               columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_probes.{ext}", dpi=220, transparent=True)
    plt.close(fig)


def fig_dpr():
    for f in sorted((RESULTS / "dpr").glob("*_by_state.csv")):
        model = f.stem.replace("_by_state", "")
        d = pd.read_csv(f).sort_values("dpr")
        fig, ax = plt.subplots(figsize=(3.2, 2.2))
        y = np.arange(len(d))
        ax.errorbar(100 * d.dpr, y, xerr=[100 * (d.dpr - d.lo), 100 * (d.hi - d.dpr)], fmt="o", ms=4, color=BLUE,
                    elinewidth=1, capsize=0)
        ax.set_yticks(y, [f"{s} ({n})" for s, n in zip(d.state, d.speakers, strict=True)])
        for tick, s in zip(ax.get_yticklabels(), d.state, strict=True):
            if s == "Haryana":
                tick.set_fontweight("bold")
        ax.set_xlabel(f"Doubled-phone rate, % of consonants ({model.upper()})")
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout(pad=0.3)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_dpr_{model}.{ext}", dpi=220, transparent=True)
        plt.close(fig)


DARK, LIGHT, LINK = "#12352a", "#5c8f72", "#b7cbbe"   # ordinal pair, validated on white: seen / new speakers


def _clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _legend(ax, labels):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", ms=5, color=c, label=lab) for c, lab in zip((DARK, LIGHT), labels, strict=True)]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=1.2, borderaxespad=0.2)


def fig_lookups():
    cfg = pd.read_csv(RESULTS / "tables" / "configs.csv").set_index("config")
    base = pd.read_csv(RESULTS / "baselines.csv")
    knn = pd.read_csv(RESULTS / "tables" / "knn_transcripts.csv").set_index(["transcripts", "protocol", "k"])
    pic = pd.read_csv(RESULTS / "rebuild_checks" / "picture_lookup.csv").set_index(["prompts", "protocol", "baseline"])

    def bl(name, proto):
        return base[(base.baseline == name) & (base.protocol == proto) & (base.prompts == "all") & (base.split == "test")].recall1.iloc[0]
    rows = [("Speaker-ID lookup", bl("speaker_lookup", "prism"), bl("speaker_lookup", "speaker_split")),
            ("Picture-ID lookup", pic.loc[("all", "prism", "picture lookup"), "recall1"],
             pic.loc[("all", "speaker_split", "picture lookup"), "recall1"]),
            ("ECAPA voice probe", cfg.loc["dense_ecapa_rebuild_prism", "recall1_mean"],
             cfg.loc["dense_ecapa_rebuild_speaker_split", "recall1_mean"]),
            ("Transcript matcher (W2V2)", knn.loc[("w2v2", "prism", 1), "recall1"], knn.loc[("w2v2", "speaker_split", 1), "recall1"]),
            ("ZIPA phone bigrams", cfg.loc["tp_zipa_rebuild_phone_bigram_prism", "recall1_mean"],
             cfg.loc["tp_zipa_rebuild_phone_bigram_speaker_split", "recall1_mean"]),
            ("W2V2 hidden states, BiGRU", cfg.loc["rp_w2v2_rebuild_L24_gru_prism", "recall1_mean"],
             cfg.loc["rp_w2v2_rebuild_L24_gru_speaker_split", "recall1_mean"]),
            ("PRiSM's character BiGRU (W2V2)", cfg.loc["tp_w2v2_rebuild_char_gru_prism", "recall1_mean"],
             cfg.loc["tp_w2v2_rebuild_char_gru_speaker_split", "recall1_mean"]),
            ("Majority location", bl("majority", "prism"), bl("majority", "speaker_split"))]
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    y = np.arange(len(rows))[::-1]
    for yi, (_, a, b) in zip(y, rows, strict=True):
        ax.plot([min(a, b), max(a, b)], [yi, yi], color=LINK, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([a], [yi], s=26, color=DARK, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter([b], [yi], s=26, color=LIGHT, zorder=3, edgecolor="white", linewidth=0.8)
        off = 1.6 + max(0.0, 3.0 - abs(a - b)) / 2
        ax.text(max(a, b) + off, yi, f"{max(a, b):.1f}", va="center", ha="left", color=INK)
        ax.text(min(a, b) - off, yi, f"{min(a, b):.1f}", va="center", ha="right", color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-5, 105)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Test Recall@1 on rebuilt Vaani-Hi (%)")
    _clean(ax)
    _legend(ax, ("test speakers also in training (PRiSM's split)", "new speakers (speaker-disjoint split)"))
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_lookups.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_order():
    """Recall@1 gain from order (a minus b, paired, 95% CI) under four conditions that remove one cue after another:
    the rebuild with test speakers seen in training (PRiSM's split, 95% CI over speakers), new speakers
    (speaker-disjoint split), and the benchmark with all pictures and with shared pictures only (95% CI over speaker
    groups). Colour marks seen against new speakers; squares mark the benchmark, hollow ones its shared pictures."""
    comp = pd.read_csv(RESULTS / "tables" / "comparisons.csv").set_index(["a", "b"])
    bp = pd.read_csv(RESULTS / "benchmark" / "paired.csv").set_index(["track", "a", "b"])
    rows = [("Phone BiGRU vs shuffled\nphones, W2V2", "tp_w2v2_rebuild_phone_gru", "tp_w2v2_rebuild_phone_shuffle"),
            ("Phone BiGRU vs shuffled\nphones, ZIPA", "tp_zipa_rebuild_phone_gru", "tp_zipa_rebuild_phone_shuffle"),
            ("Hidden-state BiGRU vs\nchunk-shuffled, W2V2", "rp_w2v2_rebuild_L24_gru", "rp_w2v2_rebuild_L24_chunkshuffle"),
            ("Phone bigrams vs\nunigrams, W2V2", "tp_w2v2_rebuild_phone_bigram", "tp_w2v2_rebuild_phone_unigram"),
            ("Phone bigrams vs\nunigrams, ZIPA", "tp_zipa_rebuild_phone_bigram", "tp_zipa_rebuild_phone_unigram")]
    conds = [("seen speakers (PRiSM's split)", DARK, "o", DARK),
             ("new speakers (speaker-disjoint)", LIGHT, "o", LIGHT),
             ("benchmark, all pictures", LIGHT, "s", LIGHT),
             ("benchmark, shared pictures", LIGHT, "s", "white")]

    def get(cond, a, b):
        if cond < 2:
            r = comp.loc[(f"{a}_{('prism', 'speaker_split')[cond]}", f"{b}_{('prism', 'speaker_split')[cond]}")]
        else:
            r = bp.loc[(("all", "shared")[cond - 2], a, b)]
        return r.recall1_diff, r.recall1_lo, r.recall1_hi
    fig, ax = plt.subplots(figsize=(3.15, 3.15))
    y = np.arange(len(rows))[::-1] * 1.0
    dys = (0.3, 0.1, -0.1, -0.3)
    for yi, (_, a, b) in zip(y, rows, strict=True):
        for c, ((_, col, mk, face), dy) in enumerate(zip(conds, dys, strict=True)):
            e, lo, hi = get(c, a, b)
            ax.plot([lo, hi], [yi + dy] * 2, color=col, lw=1.2, solid_capstyle="round", zorder=2)
            ax.scatter([e], [yi + dy], s=15, marker=mk, facecolor=face, edgecolor=col, linewidth=0.9, zorder=3)
    ax.axhline(y[2] - 0.5, color=GRID, lw=0.6)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Recall@1 gain from order (points)")
    _clean(ax)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=mk, ls="", ms=4.5, markerfacecolor=face, markeredgecolor=col, label=lab)
         for lab, col, mk, face in conds]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.62, 1.0), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.2, fontsize=7)
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_order.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_benchmark():
    """Cross-validated benchmark: Recall@1 lift over the majority (95% CI over speaker groups) per probe; every test
    speaker is new, so all marks use the new-speaker colour, and squares as in fig_order; filled = all pictures,
    hollow = shared pictures only. Probes run on one track only show one mark."""
    f = RESULTS / "benchmark" / "scores.csv"
    if not f.exists():
        return
    sc = pd.read_csv(f).set_index(["track", "probe"])
    # the probes the report discusses; Table tab_benchmark has every row
    groups = [[("Picture-ID lookup", "picture lookup")],
              [("ECAPA voice probe", "dense_ecapa_rebuild"), ("Channel probe", "dense_channel_rebuild")]]
    for rec in ("W2V2", "ZIPA"):
        groups.append([(f"{rec} {lab}", f"tp_{rec.lower()}_rebuild_{k}") for lab, k in
                       [("phone bigram", "phone_bigram"), ("phone BiGRU", "phone_gru"), ("shuffled BiGRU", "phone_shuffle")]])
    for rec, layer in (("W2V2", "L24"), ("ZIPA", "L7")):    # hidden states of each recognizer's last layer
        groups.append([(f"{rec} hidden, {lab}", f"rp_{rec.lower()}_rebuild_{layer}_{k}") for lab, k in
                       [("attention", "attn"), ("BiGRU", "gru"), ("chunk-shuffled", "chunkshuffle")]])
    groups = [[(lab, k) for lab, k in g if ("all", k) in sc.index] for g in groups]
    groups = [g for g in groups if g]
    rows, ys, y, seps = [], [], 0.0, []
    for g in groups:
        for lab, k in g:
            rows.append((lab, k))
            ys.append(y)
            y -= 1
        seps.append(y + 0.5)
        y -= 0.4
    fig, ax = plt.subplots(figsize=(3.15, 0.17 * len(rows) + 0.75))
    for yi, (_, k) in zip(ys, rows, strict=True):
        for track, dy, face in (("all", 0.17, LIGHT), ("shared", -0.17, "white")):
            if (track, k) not in sc.index:
                continue
            r = sc.loc[(track, k)]
            ax.plot([r.recall1_vs_majority_lo, r.recall1_vs_majority_hi], [yi + dy] * 2, color=LIGHT, lw=1.3,
                    solid_capstyle="round", zorder=2)
            ax.scatter([r.recall1_vs_majority], [yi + dy], s=15, marker="s", facecolor=face, edgecolor=LIGHT, linewidth=1.0,
                       zorder=3)
    for sy in seps[:-1]:
        ax.axhline(sy - 0.2, color=GRID, lw=0.6)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_ylim(min(ys) - 0.7, 0.7)
    ax.set_xlabel("Recall@1 above the majority baseline (points)")
    _clean(ax)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="s", ls="", ms=4.5, markerfacecolor=fc, markeredgecolor=LIGHT, label=lab)
         for fc, lab in ((LIGHT, "all pictures"), ("white", "shared pictures"))]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=1.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_benchmark.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    fig_probes()
    fig_dpr()
    fig_lookups()
    fig_order()
    fig_benchmark()
    print(sorted(p.name for p in out.iterdir()))
