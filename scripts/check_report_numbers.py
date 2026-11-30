"""Cross-check of every number quoted in the report's prose (paper/report.tex) against results/.

Each entry maps a phrase exactly as the report prints it to the same phrase rebuilt from the results files at the
printed precision. A phrase that is missing from the report, or that differs from its recomputed version, is listed
and the script exits with status 1. Tables and figures need no entry: scripts/make_tables.py and
scripts/make_figures.py generate them. When the prose changes, update the matching entry here.

The final report (--tex paper/final.tex) is checked against the same claims, less those it no longer makes
(FINAL_DROP), plus its own (FINAL_EXTRA); it also fails while any \\pending{...} draft marker is left in it.

Run:    uv run python scripts/check_report_numbers.py [--tex paper/final.tex]   (also run by `make report`, `make final`)
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sal.paths import DATA, OUTPUTS, RESULTS, ROOT

R = str(RESULTS) + "/"
ap = argparse.ArgumentParser()
ap.add_argument("--tex", default=str(ROOT / "paper" / "report.tex"))
args = ap.parse_args()
FINAL = args.tex.endswith("final.tex")
tex = Path(args.tex).read_text()
flat = re.sub(r"\s+", " ", tex)

cfg = pd.read_csv(R + "tables/configs.csv").set_index("config")
base = pd.read_csv(R + "baselines.csv")
comp = pd.read_csv(R + "tables/comparisons.csv").set_index(["a", "b"])
knn = pd.read_csv(R + "tables/knn_transcripts.csv").set_index(["transcripts", "protocol", "k"])
pic = pd.read_csv(R + "rebuild_checks/picture_lookup.csv").set_index(["prompts", "protocol", "baseline"])
look = pd.read_csv(R + "rebuild_checks/lookalike.csv").set_index("probe")
oo = pd.read_csv(R + "official/order_clean.csv").set_index(["protocol", "a"])
ocl = pd.read_csv(R + "official/scores_clean.csv")
odup = pd.read_csv(R + "official/scores_by_duplication.csv").set_index("probe")
pc_seeds = pd.read_csv(R + "tables/prosody_checks.csv")   # one block per seed; the progress report quoted seed 42
pc = pc_seeds[pc_seeds.seed == 42].set_index(["subset", "comparison"])
mdl = pd.read_csv(R + "mdl/summary.csv").set_index("config")
dbl = pd.read_csv(R + "gemination/model_doubling.csv").set_index(["model", "region"])
ctrl = pd.read_csv(R + "tables/control.csv").set_index("probe")
cues = pd.read_csv(R + "tables/shared_cues.csv").set_index(["data", "split"])
mm = open(R + "gemination/mixed_model.txt").read()
rb = open(R + "gemination/robustness.txt").read()
audit = open(R + "official/audit.txt").read()
cal = open(R + "official/speaker_calibration.txt").read()
sp = pd.read_parquet(DATA / "vaani_hi_rebuild" / "splits.parquet")
pr = pd.read_parquet(DATA / "vaani_hi_rebuild" / "prompts.parquet")
meta = pd.read_parquet(DATA / "vaani_hi_rebuild" / "vaani_hi_rebuild.parquet", columns=["audio_seconds", "district"])


def bl(name, proto):
    return base[(base.baseline == name) & (base.protocol == proto) & (base.prompts == "all") & (base.split == "test")].iloc[0]


def seed(c):
    v = [json.load(open(f))["metrics"]["test"]["recall1"] for f in sorted(glob.glob(R + f"runs/{c}_s*/metrics.json"))]
    return np.mean(v), np.std(v, ddof=1)


def f1(x):
    return f"{x:.1f}"


def ci(e, lo, hi):
    """Estimate with its interval, minus signs as the report sets them."""
    return f"{e:.1f} [{lo:.1f}, {hi:.1f}]".replace("-", "$-$")


def o(proto, a):
    return oo.loc[(proto, a)]


def cp(a, b):
    return comp.loc[(a, b)]


leak = 100 * sp.loc[sp.prism == "test", "speaker"].isin(set(sp.loc[sp.prism == "train", "speaker"])).mean()
spk = sp.groupby("speaker").size()
grp = sp["speaker"].map(pd.read_csv(R + "benchmark/speaker_groups.csv", index_col=0)["group"])
te_s = sp[sp.speaker_split == "test"]
lookalike_spk = te_s.loc[grp[te_s.index].isin(set(grp[sp.speaker_split == "train"])), "speaker"].nunique()
rows_o, distinct_o = int(re.search(r"rows (\d+)", audit)[1]), int(re.search(r"distinct audio clips (\d+)", audit)[1])
dup_o = int(re.search(r"duplicated clips (\d+)", audit)[1])
new_spk = ocl[(ocl.protocol == "speaker_split") & (ocl.probe != "majority")].recall1
claims = {
 # abstract / intro
 "45.5 Recall@1": f1(seed("tp_w2v2_official_char_gru_prism")[0]) + " Recall@1",
 "speakers apart scores 55.1": "speakers apart scores " + f1(seed("dense_ecapa_official_prism")[0]),
 "speaker scores 98.0": "speaker scores " + f1(bl("speaker_lookup", "prism").recall1),
 "was described scores 61.8": "was described scores " + f1(pic.loc[("all", "prism", "picture lookup"), "recall1"]),
 # data
 "obtained 22,551 utterances (40.3 hours)": f"obtained {len(sp):,} utterances ({meta.audio_seconds.sum()/3600:.1f} hours)",
 "26 pincodes in 9 states": f"{sp.pincode.nunique()} pincodes in {sp.state.nunique()} states",
 "the rebuild has 1,570 speakers, with a median of 5 and at most 257": f"the rebuild has {spk.size:,} speakers, with a median of {spk.median():.0f} and at most {spk.max()}",
 "26,385 rows but only 21,481 distinct": f"{rows_o:,} rows but only {distinct_o:,} distinct",
 "4,559 recordings appear in two to four rows": f"{dup_o:,} recordings appear in two to four rows",
 "28.0\\% of test rows": f"{100*pd.read_csv(R+'official/leakage.csv').set_index('split').loc['test','exact_audio_in_train']:.1f}\\% of test rows",
 "844\\,km from its post offices": f"{pd.read_csv(R+'official/coordinates_audit.csv').iloc[0].km_from_valid_median:.0f}\\,km from its post offices",
 "97.9\\% of test utterances": f"{leak:.1f}\\% of test utterances",
 "68\\% of our utterances": f"{100*(pr.prompt_type=='SPECIFIC').mean():.0f}\\% of our utterances",
 # RQ0
 "reaches 98.0 Recall@1, against 10.5": f"reaches {f1(bl('speaker_lookup','prism').recall1)} Recall@1, against {f1(bl('majority','prism').recall1)}",
 "embedding reaches 41.6": "embedding reaches " + f1(cfg.loc["dense_ecapa_rebuild_prism", "recall1_mean"]),
 "ECAPA still scores 33.2 against a control majority of 14.0": f"ECAPA still scores {f1(ctrl.loc['dense_ecapa_rebuild_prism','control_recall1'])} against a control majority of {f1(ctrl.loc['dense_ecapa_rebuild_prism','control_majority'])}",
 "ECAPA scores 10.1, the majority level": f"ECAPA scores {f1(cfg.loc['dense_ecapa_rebuild_speaker_split','recall1_mean'])}, the majority level",
 "matcher reaches 39.6 under": "matcher reaches " + f1(knn.loc[("w2v2","prism",1),"recall1"]) + " under",
 "for 25\\% of test utterances": f"for {100*knn.loc[('w2v2','prism',1),'nn_same_speaker']:.0f}\\% of test utterances",
 "On new speakers it scores 18.2": "On new speakers it scores " + f1(knn.loc[("w2v2","speaker_split",1),"recall1"]),
 "picture ID scores 61.8 [58.9, 64.7]": "picture ID scores " + ci(*pic.loc[("all","prism","picture lookup"),["recall1","lo","hi"]]),
 "and 27.5 [20.7, 36.5] on new speakers": "and " + ci(*pic.loc[("all","speaker_split","picture lookup"),["recall1","lo","hi"]]) + " on new speakers",
 "lookup scores 10.1, below that subset's majority of 21.3": f"lookup scores {f1(pic.loc[('shared','speaker_split','picture lookup'),'recall1'])}, below that subset's majority of {f1(pic.loc[('shared','speaker_split','majority'),'recall1'])}",
 "by 13.7 [8.2, 19.1] points for W2V2 and 12.5 [7.6, 17.5] for ZIPA": "by {} points for W2V2 and {} for ZIPA".format(*[ci(*cfg.loc[f"tp_{m}_rebuild_phone_bigram_prism_generic", ["lift_recall1", "lift_recall1_lo", "lift_recall1_hi"]]) for m in ("w2v2", "zipa")]),
 "In 34.8\\% of its test utterances": "In {:.1f}\\% of its test utterances".format(cues.loc[("Rebuild", "speaker_split"), "same_group"]),
 "control labels (43.5 against a majority of 14.0)": "control labels ({:.1f} against a majority of {:.1f})".format(*cues.loc[("Rebuild, control labels", "prism"), ["lookup", "majority"]]),
 "at 21.3 Recall@1, 10.6 [6.2, 15.9] points": f"at {f1(cfg.loc['tp_zipa_rebuild_phone_bigram_speaker_split','recall1_mean'])} Recall@1, " + ci(*cfg.loc['tp_zipa_rebuild_phone_bigram_speaker_split',['lift_recall1','lift_recall1_lo','lift_recall1_hi']]) + " points",
 # release
 "45.5\\,$\\pm$\\,1.1": "{:.1f}\\,$\\pm$\\,{:.1f}".format(*seed("tp_w2v2_official_char_gru_prism")),
 "ECAPA voice embedding reaches 55.1 and the transcript matcher 58.9": f"ECAPA voice embedding reaches {f1(seed('dense_ecapa_official_prism')[0])} and the transcript matcher {f1(odup.loc['nearest-neighbour transcript (1-NN)','all_recall1'])}",
 "(19,731 rows)": f"({len(pd.read_parquet(R + 'official/splits_clean.parquet')):,} rows)",
 "into 375 pseudo-speakers": "into " + re.search(r"official: (\d+) pseudo-speakers", cal)[1] + " pseudo-speakers",
 "leaves 2.1\\% of test speakers": "leaves " + re.search(r"chosen threshold [\d.]+ \(rebuild true test leakage ([\d.]+)%", cal)[1] + "\\% of test speakers",
 "between 3.4 and 9.6": f"between {new_spk.min():.1f} and {new_spk.max():.1f}",
 "majority of 6.8": "majority of " + f1(ocl[(ocl.protocol=='speaker_split')&(ocl.probe=='majority')].recall1.iloc[0]),
 # RQ1
 "by 18.6 [15.5, 22.3] points": "by " + ci(*o("prism","tp_w2v2_official_phone_gru")[["diff","lo","hi"]]) + " points",
 "by $-$0.3 [$-$3.5, 2.4]": "by " + ci(*o("speaker_split","tp_w2v2_official_phone_gru")[["diff","lo","hi"]]),
 "(3.9 for W2V2, 4.3 for ZIPA)": f"({f1(cp('tp_w2v2_rebuild_phone_gru_prism','tp_w2v2_rebuild_phone_shuffle_prism').recall1_diff)} for W2V2, {f1(cp('tp_zipa_rebuild_phone_gru_prism','tp_zipa_rebuild_phone_shuffle_prism').recall1_diff)} for ZIPA)",
 "($-$3.5 [$-$6.5, $-$1.0] and 0.4 [$-$1.9, 2.9])": "(" + ci(*cp('tp_w2v2_rebuild_phone_gru_speaker_split','tp_w2v2_rebuild_phone_shuffle_speaker_split')[['recall1_diff','recall1_lo','recall1_hi']]) + " and " + ci(*cp('tp_zipa_rebuild_phone_gru_speaker_split','tp_zipa_rebuild_phone_shuffle_speaker_split')[['recall1_diff','recall1_lo','recall1_hi']]) + ")",
 "by 4.8 [2.6, 6.9] points for W2V2 and 7.8": "by " + ci(*cp('tp_w2v2_rebuild_phone_bigram_speaker_split','tp_w2v2_rebuild_phone_unigram_speaker_split')[['recall1_diff','recall1_lo','recall1_hi']]) + " points for W2V2 and " + f1(cp('tp_zipa_rebuild_phone_bigram_speaker_split','tp_zipa_rebuild_phone_unigram_speaker_split').recall1_diff),
 "by 3.5 [2.1, 5.1] for W2V2": "by " + ci(*cp('tp_w2v2_rebuild_phone_bigram_speaker_split','tp_w2v2_rebuild_char_bigram_speaker_split')[['recall1_diff','recall1_lo','recall1_hi']]) + " for W2V2",
 "gain is 1.8 [$-$0.9, 4.7]": "gain is " + ci(*o("speaker_split","tp_w2v2_official_phone_bigram")[["diff","lo","hi"]]),
 "only 59 test pseudo-speakers": f"only {ocl[ocl.protocol=='speaker_split'].test_pseudo_speakers.iloc[0]} test pseudo-speakers",
 "save 7.9\\,kbits": f"save {mdl.loc['mdl_zipa_rebuild_phone_bigram_speaker_split','gain_over_prior']:.1f}\\,kbits",
 "against 21.0\\,kbits": f"against {mdl.loc['mdl_zipa_rebuild_phone_bigram_prism','gain_over_prior']:.1f}\\,kbits",
 # RQ2
 "We measured 26,033 single voiceless stops between vowels, from 3,003 speakers": "We measured {:,} single voiceless stops between vowels, from {:,} speakers".format(*map(int, re.search(r"tokens (\d+), speakers (\d+)", mm).groups())),
 "$\\times$1.14 [1.11, 1.18] as long": "$\\times${:.2f} [{:.2f}, {:.2f}] as long".format(*map(float, re.search(r"primary\).*?x([\d.]+) \(95% CI x([\d.]+) to x([\d.]+)", mm).groups())),
 "closure $\\times$1.26 [1.21, 1.31]": "closure $\\times${:.2f} [{:.2f}, {:.2f}]".format(*map(float, re.search(r"closure, tokens with a burst.*?x([\d.]+) \(95% CI x([\d.]+) to x([\d.]+)", mm).groups())),
 "($\\times$1.13 to $\\times$1.15)": "($\\times${:.2f} to $\\times${:.2f})".format(min(map(float, re.findall(r"district \w+ vs NewDelhi: x([\d.]+)", rb))), max(map(float, re.findall(r"district \w+ vs NewDelhi: x([\d.]+)", rb)))),
 "in 45 of 57": "in " + "{} of {}".format(*re.search(r"Haryana longer in (\d+) of (\d+) words", rb).groups()),
 "model ($\\times$1.14)": "model ($\\times${:.2f})".format(float(re.search(r"speaker level:.*?x([\d.]+)", rb)[1])),
 "$\\times$1.59 [1.51, 1.67]": "$\\times${} [{}, {}]".format(*re.search(r"validity: lexical geminate voiceless interval = x([\d.]+) of single \(95% CI x([\d.]+) to x([\d.]+)\)", mm).groups()),
 "for only 1.0\\% of the Haryana stops and ZIPA for 1.9\\%": f"for only {100*dbl.loc[('w2v2','Haryana'),'doubled_share']:.1f}\\% of the Haryana stops and ZIPA for {100*dbl.loc[('zipa','Haryana'),'doubled_share']:.1f}\\%",
 "(AUC 0.73": f"(AUC {dbl.loc[('w2v2','Haryana'),'auc_voi_predicts_doubling']:.2f}",
 "are not (0.46)": f"are not ({dbl.loc[('zipa','Haryana'),'auc_voi_predicts_doubling']:.2f})",
 "(1.00\\% against 1.17\\%, $p = 0.012$)": "({:.2f}\\% against {:.2f}\\%, $p = {:.3f}$)".format(*(lambda r: (100*r.haryana, 100*r.rest, r.p))(pd.read_csv(R+'dpr/w2v2_haryana_vs_rest.csv').iloc[0])),
 "(1.63\\% against 1.82\\%, $p = 0.30$)": "({:.2f}\\% against {:.2f}\\%, $p = {:.2f}$)".format(*(lambda r: (100*r.haryana, 100*r.rest, r.p))(pd.read_csv(R+'dpr/zipa_haryana_vs_rest.csv').iloc[0])),
 # RQ3
 "(4.8 Recall@1 on new speakers)": f"({f1(cfg.loc['dense_prosody_rebuild_speaker_split','recall1_mean'])} Recall@1 on new speakers)",
 "scores 11.3 on new speakers against a majority of 10.0, a difference of 1.3 [$-$5.1, 7.8]": f"scores {json.load(open(R+'runs/prosody_gru_speaker_split_s42/metrics.json'))['metrics']['test']['recall1']:.1f} on new speakers against a majority of {f1(bl('majority','speaker_split').recall1)}, a difference of " + ci(*pc.loc[('all','prosody - majority, Recall@1'),['diff','lo','hi']]),
 "from 441 to 426\\,km ($-$14.9 [$-$21.6, $-$8.1])": "from {:.0f} to {:.0f}\\,km (".format(*pd.read_csv(R+'tables/fusion_tp_zipa_rebuild_phone_gru_speaker_split__prosody_gru_speaker_split.csv').iloc[0][['a_mean_km','fused_mean_km']]) + ci(*pc.loc[('all','fusion - transcript, km'),['diff','lo','hi']]) + ")",
 "($-$1.2 [$-$3.4, 0.8])": "(" + ci(*pc.loc[('all','fusion - transcript, Recall@1'),['diff','lo','hi']]) + ")",
 # checks
 "merges 1,570 codes into 1,327 groups": "merges {:,} codes into {:,} groups".format(*map(int, re.search(r"(\d+) codes -> (\d+) groups", open(R+'benchmark/report.txt').read()).groups())),
 "49 of 223 test speakers": f"{lookalike_spk} of {te_s.speaker.nunique()} test speakers",
 "$+$9.1 on their utterances and $-$4.2 [$-$12.1, 2.2]": "$+${:.1f} on their utterances and ".format(look.loc['dense_ecapa_rebuild_speaker_split','lookalike_lift']) + ci(*look.loc['dense_ecapa_rebuild_speaker_split',['strict_lift','strict_lift_lo','strict_lift_hi']]),
 "phone bigrams $+$11.6 [5.2, 17.6]": "phone bigrams $+$" + ci(*look.loc['tp_zipa_rebuild_phone_bigram_speaker_split',['strict_lift','strict_lift_lo','strict_lift_hi']]),
 "from 132 to 48\\,km [$-$14, 123]": "from {:.0f} to {:.0f}\\,km [{:.0f}, {:.0f}]".format(pc.loc[('all','best constant - prosody, km'),'diff'], *pc.loc[('strict','best constant - prosody, km'),['diff','lo','hi']]).replace("-", "$-$"),
 "stays at $-$12.9\\,km [$-$20.0, $-$5.1]": "stays at " + "{:.1f}\\,km [{:.1f}, {:.1f}]".format(*pc.loc[('strict','fusion - transcript, km'),['diff','lo','hi']]).replace("-", "$-$"),
 "454552 (Dhar) by 266\\,km and 834008 (Ranchi) by 61\\,km": "454552 (Dhar) by {:.0f}\\,km and 834008 (Ranchi) by {:.0f}\\,km".format(*pd.read_csv(R+'rebuild_checks/coordinates.csv').query("data=='rebuild'").set_index('pincode').loc[[454552, 834008],'km_from_cluster']),
 # status
 "transcribed 72,899 utterances": "transcribed {:,} utterances".format(
     sum(pq.ParquetFile(OUTPUTS / "transcripts" / f"w2v2_{x}.parquet").metadata.num_rows for x in ("rebuild", "official", "districts"))),
 "New Delhi, 23,963 utterances": "New Delhi, {:,} utterances".format(pq.ParquetFile(OUTPUTS / "transcripts" / "w2v2_districts.parquet").metadata.num_rows),
 "three of them have latitude and longitude": "{} of them have latitude and longitude".format(
     {"3": "three"}.get(re.search(r"(\d+) of \d+ offices have invalid", audit)[1], "?")),
 "trained 392 probe runs": f"trained {sum('_bench' not in f for f in glob.glob(R+'runs/*/metrics.json'))} probe runs",
 "measured 26,033 stops": "measured {:,} stops".format(int(re.search(r"tokens (\d+)", mm)[1])),
 "(17.1\\% against 16.4--20.0\\% for W2V2, 20.0\\% against 18.2--22.4\\% for ZIPA)": "({}\\% against {}--{}\\% for W2V2, {}\\% against {}--{}\\% for ZIPA)".format(*[x for m in ('w2v2','zipa') for x in (lambda d: (f"{100*d.set_index('state').loc['Haryana','closed_share']:.1f}", f"{100*d[d.state!='Haryana'].closed_share.min():.1f}", f"{100*d[d.state!='Haryana'].closed_share.max():.1f}"))(pd.read_csv(R+f'nidhi/{m}_syllables_by_state.csv'))]),
}
if FINAL:
    # The final report is checked only against the claims below (FINAL_EXTRA): it was rewritten from scratch, so the
    # progress report's phrases above do not carry over. Each key is a phrase exactly as final.tex prints it; each
    # value rebuilds that phrase from results/. Qualitative claims print the phrase when the data satisfy them and
    # "FALSE: ..." otherwise.
    bench = pd.read_csv(R + "benchmark/scores.csv").set_index(["track", "probe"])
    bpair = pd.read_csv(R + "benchmark/paired.csv").set_index(["track", "a", "b"])
    holm = pd.read_csv(R + "benchmark/checks_holm.csv").set_index(["track", "a", "b"])
    brep = open(R + "benchmark/report.txt").read()
    fold_tests = [int(x) for x in re.findall(r"all_f\d: train \d+, val \d+, test (\d+)", brep)]
    sh = re.search(r"shared: (\d+) utterances, \d+ speaker codes, (\d+) groups, (\d+) pincodes", brep)
    perm = pd.read_csv(R + "benchmark/checks_permutation.csv").set_index(["set", "probe"])
    cond = pd.read_csv(R + "benchmark/checks_conditional.csv").set_index(["set", "probe"])
    tra = pd.read_csv(R + "benchmark/checks_transfer.csv").set_index("probe")
    lka = pd.read_csv(R + "benchmark/checks_lookalike.csv").set_index("split")
    bands = pd.read_csv(R + "gemination/channel_bands.csv").set_index(["kind", "band"])
    chk = open(R + "gemination/channel_check.txt").read()
    ts = json.load(open(R + "order_ablation/testshuffle_s42.json"))
    fus = pd.read_csv(R + "tables/fusion_tp_zipa_rebuild_phone_gru_speaker_split__prosody_gru_speaker_split.csv")
    ctl = ctrl.reset_index()
    ctl_prism = ctl[(ctl.protocol == "prism") & (ctl.probe != "dense_ecapa_rebuild_prism")]
    ctl_new = ctl[ctl.protocol == "speaker_split"]
    folds_lk = lka.loc[[i for i in lka.index if i.startswith("benchmark")], "share_above_0.757"]
    tr_lifts = tra.loc[tra["kind"] == "probe", "recall1_vs_shared_majority"]
    snr_med = re.search(r"snr_db: Haryana ([\d.]+) .*?, Delhi ([\d.]+) ", chk).groups()
    gem_hi = bands.loc[("geminate", "high")]
    plot_src = open(ROOT / "proposal" / "make_plot.py").read()       # PRiSM Tables 4 and 7, typed in for the proposal
    prism_tp = float(re.search(r"tp\s*=\s*\[[\d.]+, ([\d.]+)", plot_src)[1])      # W2V2P-LV60 is the second model
    prism_rp = float(re.search(r"rp\s*=\s*\[[\d.]+, ([\d.]+)", plot_src)[1])
    prism_km = re.search(r"Mean error: TP (\d+) km vs RP (\d+) km", open(ROOT / "docs" / "data.md").read()).groups()
    W, Z, WH, ZH = "tp_w2v2_rebuild", "tp_zipa_rebuild", "rp_w2v2_rebuild_L24", "rp_zipa_rebuild_L7"

    def lift(track, probe):
        r = bench.loc[(track, probe)]
        return r.recall1_vs_majority, r.recall1_vs_majority_lo, r.recall1_vs_majority_hi

    def below(track, probe):
        e, lo, hi = lift(track, probe)
        return ci(-e, -hi, -lo)

    def pbm(track, a, b):
        r = bpair.loc[(track, a, b)]
        return r.recall1_diff, r.recall1_lo, r.recall1_hi

    def bp(track, a, b):
        return ci(*pbm(track, a, b))

    def flip(e, lo, hi):
        return ci(-e, -hi, -lo)

    def cpr(a, b):
        r = cp(a, b)
        return r.recall1_diff, r.recall1_lo, r.recall1_hi

    def band(kind, b):
        r = bands.loc[(kind, b)]
        return f"$\\times${r.effect:.2f} [{r.lo:.2f}, {r.hi:.2f}]"

    def rmean(c):
        return cfg.loc[c, "recall1_mean"]

    def check(ok, phrase, why):
        return phrase if ok else f"FALSE: {why}"

    def p2(x):
        return f"{x:.2f}"

    probes_shared = [p for t, p in bench.index if t == "shared" and bench.loc[(t, p), "kind"] == "probe"]
    probes_all = [p for t, p in bench.index if t == "all" and bench.loc[(t, p), "kind"] == "probe"]
    refs_shared = [p for t, p in bench.index if t == "shared" and p not in ("majority", "best constant")]
    # order comparisons with new speakers: rebuild speaker-disjoint split and both benchmark tracks
    order_pairs = [(f"{W}_phone_gru", f"{W}_phone_shuffle"), (f"{Z}_phone_gru", f"{Z}_phone_shuffle"),
                   (f"{WH}_gru", f"{WH}_chunkshuffle")]
    order_new = [(cp(f"{a}_speaker_split", f"{b}_speaker_split").recall1_diff, cp(f"{a}_speaker_split", f"{b}_speaker_split").recall1_p)
                 for a, b in order_pairs]
    order_new += [(bpair.loc[(t, a, b)].recall1_diff, holm.loc[(t, a, b)].recall1_p_holm) for t in ("all", "shared")
                  for a, b in order_pairs]
    rel_rows = [("majority", None), ("nearest-neighbour transcript (1-NN)", None)] + [
        (None, k) for k in ("dense_ecapa_official", "tp_w2v2_official_phone_bigram", "tp_zipa_official_phone_bigram",
                            "tp_w2v2_official_char_gru", "tp_w2v2_official_phone_gru", "tp_w2v2_official_phone_shuffle",
                            "tp_zipa_official_char_gru", "tp_zipa_official_phone_gru", "tp_zipa_official_phone_shuffle")]
    rel_change = max(abs(seed(f"{k}_prism")[0] - seed(f"{k}_prism_clean")[0]) for _, k in rel_rows if k)
    rel_change = max(rel_change, abs(odup.loc["majority", "all_recall1"] - ocl[(ocl.protocol == "prism") & (ocl.probe == "majority")].recall1.iloc[0]),
                     abs(odup.loc["nearest-neighbour transcript (1-NN)", "all_recall1"]
                         - ocl[(ocl.protocol == "prism") & (ocl.probe == "nearest-neighbour transcript (1-NN)")].recall1.iloc[0]))
    new_rel = ocl[(ocl.protocol == "speaker_split") & (ocl.probe != "majority")].recall1
    rebuild_prism_probes = [c for c in cfg.index if c.endswith("_prism") and not c.startswith("prosody_gru")]
    rebuild_new_probes = [c for c in cfg.index if c.endswith("_speaker_split")]
    tp_prism = [c for c in cfg.index if c.startswith("tp_") and c.endswith("_prism")]
    rp_seeds = [cfg.loc[f"{WH}_{k}_{proto}", "seeds"] for k in ("attn", "gru", "chunkshuffle") for proto in ("prism", "speaker_split")]
    cond_fail = sorted(p for p in probes_shared if (("shared", p) in cond.index and cond.loc[("shared", p), "p_recall1"] >= 0.05))
    holm_n = holm.reset_index().groupby("track").size()
    ecapa_c = ctrl.loc["dense_ecapa_rebuild_prism"]
    pc_s = pc_seeds.set_index(["seed", "subset", "comparison"])
    seeds_f = sorted(pc_seeds.seed.unique())
    fk = [pc_s.loc[(s_, "all", "fusion - transcript, km")] for s_ in seeds_f]
    fr = [pc_s.loc[(s_, "all", "fusion - transcript, Recall@1")] for s_ in seeds_f]
    fs = [pc_s.loc[(s_, "strict", "fusion - transcript, km")] for s_ in seeds_f]
    hb = WH + "_gru"
    best_tp_shared = max((p for p in probes_shared if p.startswith(W)), key=lambda p: bench.loc[("shared", p), "recall1"])
    rel_ckpt = {m: json.load(open(R + f"runs/tp_{m}_rebuild_phone_bigram_speaker_split_s42/metrics.json"))["metrics"]["test"]
                for m in ("zipa", "w2v2")}
    from sal.probes.models import match_size   # noqa: E402  the 10% capacity tolerance of the order-aware probes
    import inspect   # noqa: E402
    tol = inspect.signature(match_size).parameters["tol"].default
    n_perm = int(re.search(r"N_PERM, N_BOOT, THRESH = (\d+)", open(ROOT / "scripts" / "benchmark_checks.py").read())[1])
    run_rp = open(ROOT / "scripts" / "run_rp.py").read()
    haryana_spk = sp[sp.state == "Haryana"].speaker.nunique()
    chance_same = 100 * (sp.loc[sp.prism == "test", "speaker"].map(sp.loc[sp.prism == "train", "speaker"].value_counts()).fillna(0)
                         / (sp.prism == "train").sum()).mean()
    copies = {int(k): int(v) for k, v in re.findall(r"(\d+): (\d+)", re.search(r"copies per clip \{([^}]*)\}", audit)[1])}
    shimla = re.search(r"pincode (\d+) \(Shimla, (\d+) rows\).*?(\d+) km from its valid offices; (\d+) of \d+ offices", audit)
    comp_rel = pd.read_csv(R + "official/composition.csv") if Path(R + "official/composition.csv").exists() else None
    words = {"3": "three", "2": "two", "4": "four", "5": "five"}

    FINAL_EXTRA = {
     # ---------------------------------------------------------------- abstract and introduction
     "puts 97.9\\% of test utterances": f"puts {leak:.1f}\\% of test utterances",
     "a speaker-ID lookup reaches 98.0 Recall@1 and a picture-ID lookup 61.8, against 10.5 for the majority baseline":
         f"a speaker-ID lookup reaches {f1(bl('speaker_lookup', 'prism').recall1)} Recall@1 and a picture-ID lookup {f1(pic.loc[('all', 'prism', 'picture lookup'), 'recall1'])}, against {f1(bl('majority', 'prism').recall1)} for the majority baseline",
     "Longer voiceless stops in Haryana are absent in the cleanest recordings, and pitch contours do not raise Recall@1": check(
         bands.loc[("fifth", "5"), "lo"] < 1 < bands.loc[("fifth", "5"), "hi"] and all(r.lo < 0 < r.hi for r in fr),
         "Longer voiceless stops in Haryana are absent in the cleanest recordings, and pitch contours do not raise Recall@1",
         "cleanest fifth differs or fusion changes Recall@1"),
     "absent in the cleanest recordings, and pitch contours lower the transcript probe's mean error but not its Recall@1": check(
         bands.loc[("fifth", "5"), "lo"] < 1 < bands.loc[("fifth", "5"), "hi"] and all(r.lo < 0 < r.hi for r in fr) and all(r.hi < 0 for r in fk),
         "absent in the cleanest recordings, and pitch contours lower the transcript probe's mean error but not its Recall@1", "RQ2/RQ3 summary"),
     "none of the 20 probes we ran beats the majority baseline of 20.3": check(
         all(lift("shared", p)[0] <= 0 for p in probes_shared),
         f"none of the {len(probes_shared)} probes we ran beats the majority baseline of {f1(bench.loc[('shared', 'majority'), 'recall1'])}", "a shared lift > 0"),
     "a BiGRU gains at most 1.3 points of Recall@1 from the order of phones": f"a BiGRU gains at most {max(d for d, _ in order_new):.1f} points of Recall@1 from the order of phones",
     "and no such gain survives Holm correction": check(all(p >= 0.05 for d, p in order_new if d > 0),
                                                        "and no such gain survives Holm correction", "a significant order gain"),
     "With all pictures, a BiGRU over the hidden states matches or beats the best transcript probe of the same recognizer": check(
         all(d <= 0 for d in (pbm("all", f"{W}_phone_bigram", hb)[0], pbm("all", f"{Z}_phone_bigram", ZH + "_gru")[0],
                              cpr(f"{W}_phone_bigram_speaker_split", f"{hb}_speaker_split")[0], cpr(f"{W}_phone_bigram_prism", f"{hb}_prism")[0])),
         "With all pictures, a BiGRU over the hidden states matches or beats the best transcript probe of the same recognizer",
         "a transcript probe beats the hidden-state BiGRU"),
     "a mean error of 146\\,km against 253\\,km": f"a mean error of {prism_km[0]}\\,km against {prism_km[1]}\\,km",
     "pincode) of 45.7 against 24.6": f"pincode) of {prism_tp:.1f} against {prism_rp:.1f}",
     "a speaker-ID lookup (98.0 Recall@1) and a picture-ID lookup (61.8) beat every probe": check(
         max(rmean(c) for c in rebuild_prism_probes) < pic.loc[("all", "prism", "picture lookup"), "recall1"],
         f"a speaker-ID lookup ({f1(bl('speaker_lookup', 'prism').recall1)} Recall@1) and a picture-ID lookup ({f1(pic.loc[('all', 'prism', 'picture lookup'), 'recall1'])}) beat every probe",
         "a probe beats the picture lookup"),
     "The voice probe's 41.6 is mostly speaker memorisation and falls to 10.1 on new speakers": check(
         ecapa_c.control_lift / ecapa_c.real_lift > 0.5,
         f"The voice probe's {f1(rmean('dense_ecapa_rebuild_prism'))} is mostly speaker memorisation and falls to {f1(rmean('dense_ecapa_rebuild_speaker_split'))} on new speakers",
         "control lift is not most of the real lift"),
     "the best probe beats the majority baseline by 7.5 points with all pictures":
         f"the best probe beats the majority baseline by {max(lift('all', p)[0] for p in probes_all):.1f} points with all pictures",
     "scores 6.7 points (W2V2) and 5.7 points (ZIPA) above it on the benchmark":
         f"scores {pbm('all', hb, WH + '_attn')[0]:.1f} points (W2V2) and {pbm('all', ZH + '_gru', ZH + '_attn')[0]:.1f} points (ZIPA) above it on the benchmark",
     "(28.0\\% of its test rows": f"({100*pd.read_csv(R+'official/leakage.csv').set_index('split').loc['test','exact_audio_in_train']:.1f}\\% of its test rows",
     "largest pincode 844\\,km from its post offices": f"largest pincode {pd.read_csv(R+'official/coordinates_audit.csv').iloc[0].km_from_valid_median:.0f}\\,km from its post offices",
     # ---------------------------------------------------------------- data
     "obtained 22,551 utterances (40.3 hours)": f"obtained {len(sp):,} utterances ({meta.audio_seconds.sum()/3600:.1f} hours)",
     "26 pincodes in 9 states": f"{sp.pincode.nunique()} pincodes in {sp.state.nunique()} states",
     "1,570 speaker codes, with a median of 5 and at most 257": f"{spk.size:,} speaker codes, with a median of {spk.median():.0f} and at most {spk.max()}",
     "26,385 rows but only 21,481 distinct": f"{rows_o:,} rows but only {distinct_o:,} distinct",
     "4,559 recordings appear in two to four rows": f"{dup_o:,} recordings appear in {words[str(min(k for k in copies if k > 1))]} to {words[str(max(copies))]} rows",
     "and 28.0\\% of test rows have their exact audio": f"and {100*pd.read_csv(R+'official/leakage.csv').set_index('split').loc['test','exact_audio_in_train']:.1f}\\% of test rows have their exact audio",
     "pincode 171202 in Shimla, is placed in Afghanistan, 844\\,km": f"pincode {shimla[1]} in Shimla, is placed in Afghanistan, {shimla[3]}\\,km",
     "The largest class, pincode 171202": check(comp_rel.sort_values("rows").iloc[-1].pincode == int(shimla[1]),
                                                f"The largest class, pincode {shimla[1]}", "Shimla is not the largest class"),
     "and three of Shimla's have latitude": f"and {words[shimla[4]]} of Shimla's have latitude",
     "97.9\\% of test utterances in our rebuild": f"{leak:.1f}\\% of test utterances in our rebuild",
     "with 3,581 test utterances from 223 speakers": f"with {len(te_s):,} test utterances from {te_s.speaker.nunique()} speakers",
     "68\\% of our utterances": f"{100*(pr.prompt_type=='SPECIFIC').mean():.0f}\\% of our utterances",
     "merges 1,570 codes into 1,327 speaker groups": "merges {:,} codes into {:,} speaker groups".format(*map(int, re.search(r"(\d+) codes -> (\d+) groups", brep).groups())),
     "In 34.8\\% of the speaker-disjoint split's": "In {:.1f}\\% of the speaker-disjoint split's".format(cues.loc[("Rebuild", "speaker_split"), "same_group"]),
     "454552 (Dhar) by 266\\,km and 834008 (Ranchi) by 61\\,km": "454552 (Dhar) by {:.0f}\\,km and 834008 (Ranchi) by {:.0f}\\,km".format(*pd.read_csv(R+'rebuild_checks/coordinates.csv').query("data=='rebuild'").set_index('pincode').loc[[454552, 834008],'km_from_cluster']),
     "assigned to five folds": f"assigned to {words[str(len(fold_tests))]} folds",
     "each of the 22,548 distinct utterances": "each of the {:,} distinct utterances".format(int(re.search(r"all: (\d+) utterances", brep)[1])),
     "(3,801 to 6,022 test utterances)": f"({min(fold_tests):,} to {max(fold_tests):,} test utterances)",
     "(7,157 utterances from 650 speaker groups in 24 pincodes)": f"({int(sh[1]):,} utterances from {sh[2]} speaker groups in {sh[3]} pincodes)",
     "1.1 to 7.4\\% of test utterances": f"{folds_lk.min():.1f} to {folds_lk.max():.1f}\\% of test utterances",
     "against 35.3\\% of test utterances on the speaker-disjoint split": "against {:.1f}\\% of test utterances on the speaker-disjoint split".format(lka.loc["rebuild speaker_split", "share_above_0.757"]),
     "Vaani-Hi has only 12 Haryana speakers. For RQ2": f"Vaani-Hi has only {haryana_spk} Haryana speakers. For RQ2",
     "Vaani-Hi has only 12 Haryana speakers, and New Delhi": f"Vaani-Hi has only {haryana_spk} Haryana speakers, and New Delhi",
     "New Delhi, 23,963 utterances": "New Delhi, {:,} utterances".format(pq.ParquetFile(OUTPUTS / "transcripts" / "w2v2_districts.parquet").metadata.num_rows),
     # ---------------------------------------------------------------- method
     "(within 10\\% of its trainable parameters)": f"(within {100*tol:.0f}\\% of its trainable parameters)",
     "200\\,ms chunks are put in random order": check("chunk_shuffle_ms=200 if args.probe == \"chunkshuffle\"" in run_rp,
                                                      "200\\,ms chunks are put in random order", "chunk size is not 200 ms"),
     "(layer 24) under both splits with five seeds, and on the benchmark with three seeds per fold": check(
         all(n == 5 for n in rp_seeds) and all(bench.loc[(t, WH + "_" + k), "seeds_per_fold"] == 3 for t in ("all", "shared") for k in ("attn", "gru", "chunkshuffle")),
         "(layer 24) under both splits with five seeds, and on the benchmark with three seeds per fold", "RP seed counts differ"),
     "the attention probe and the BiGRU.": check(("shared", ZH + "_gru") not in bench.index and ("all", ZH + "_gru") in bench.index,
                                                 "the attention probe and the BiGRU.", "ZIPA hidden-state coverage changed"),
     "character 1- to 4-grams": check('ngram_range=(1, 4)' in open(ROOT / "scripts" / "benchmark_eval.py").read(), "character 1- to 4-grams", "n-gram range"),
     "log-mel energies in 40 bands over the quietest tenth of the frames": check(
         "SR, WIN, HOP, NFFT, NMEL, QUIET = 16000, 400, 160, 512, 40, 0.10" in open(ROOT / "src" / "sal" / "channel.py").read(),
         "log-mel energies in 40 bands over the quietest tenth of the frames", "channel feature settings changed"),
     "two splits have five seeds and probes on each benchmark fold three": check(
         all(cfg.loc[c, "seeds"] == 5 for c in rebuild_prism_probes + rebuild_new_probes if not c.startswith("prosody_gru"))
         and all(bench.loc[i, "seeds_per_fold"] == 3 for i in bench.index if bench.loc[i, "kind"] == "probe"),
         "two splits have five seeds and probes on each benchmark fold three", "seed counts differ"),
     "(28 with all pictures, 24 on shared pictures)": "({} with all pictures, {} on shared pictures)".format(holm_n["all"], holm_n["shared"]),
     "(2,000 shuffles)": f"({n_perm:,} shuffles)",
     # ---------------------------------------------------------------- RQ0
     "A speaker-ID lookup reaches 98.0 Recall@1 and a picture-ID lookup 61.8 [58.9, 64.7], against 10.5 for the majority baseline":
         f"A speaker-ID lookup reaches {f1(bl('speaker_lookup','prism').recall1)} Recall@1 and a picture-ID lookup " + ci(*pic.loc[("all","prism","picture lookup"),["recall1","lo","hi"]]) + f", against {f1(bl('majority','prism').recall1)} for the majority baseline",
     "The best trained probe, the ECAPA voice probe, reaches 41.6": check(
         max(rebuild_prism_probes, key=rmean) == "dense_ecapa_rebuild_prism",
         f"The best trained probe, the ECAPA voice probe, reaches {f1(rmean('dense_ecapa_rebuild_prism'))}", "ECAPA is not the best"),
     "the character BiGRU over W2V2 transcripts, reaches 20.5": f"the character BiGRU over W2V2 transcripts, reaches {f1(rmean(W + '_char_gru_prism'))}",
     "ECAPA still reaches 33.2 against a control majority of 14.0, 19.1 points above it":
         f"ECAPA still reaches {f1(ecapa_c.control_recall1)} against a control majority of {f1(ecapa_c.control_majority)}, {f1(ecapa_c.control_lift)} points above it",
     "score between 3.9 points below and 1.9 points above the control majority":
         f"score between {-ctl_prism.control_lift.min():.1f} points below and {ctl_prism.control_lift.max():.1f} points above the control majority",
     "For 25\\% of test utterances": f"For {100*knn.loc[('w2v2','prism',1),'nn_same_speaker']:.0f}\\% of test utterances",
     "against 0.3\\% by chance": f"against {chance_same:.1f}\\% by chance",
     "the transcript probes gain at most 1.9 points from it":
         f"the transcript probes gain at most {ctl_prism[ctl_prism.probe.str.startswith('tp_')].control_lift.max():.1f} points from it",
     "With new speakers every score falls, and the picture still beats every probe": check(
         max(rmean(c) for c in rebuild_new_probes) < pic.loc[("all", "speaker_split", "picture lookup"), "recall1"]
         and all(rmean(c.replace("_prism", "_speaker_split")) < rmean(c) for c in rebuild_prism_probes if c.replace("_prism", "_speaker_split") in cfg.index),
         "With new speakers every score falls, and the picture still beats every probe", "a probe rises or beats the picture lookup"),
     "The voice probe falls to 10.1, at the majority baseline of 10.0":
         f"The voice probe falls to {f1(rmean('dense_ecapa_rebuild_speaker_split'))}, at the majority baseline of {f1(bl('majority','speaker_split').recall1)}",
     "ZIPA phone bigrams fall to 21.3, W2V2 phone bigrams to 17.8 and the BiGRU over W2V2 hidden states to 17.5":
         f"ZIPA phone bigrams fall to {f1(rmean(Z+'_phone_bigram_speaker_split'))}, W2V2 phone bigrams to {f1(rmean(W+'_phone_bigram_speaker_split'))} and the BiGRU over W2V2 hidden states to {f1(rmean(hb+'_speaker_split'))}",
     "The picture-ID lookup still reaches 27.5 [20.7, 36.5]": "The picture-ID lookup still reaches " + ci(*pic.loc[("all","speaker_split","picture lookup"),["recall1","lo","hi"]]),
     "it scores 10.1, below that subset's majority of 21.3": f"it scores {f1(pic.loc[('shared','speaker_split','picture lookup'),'recall1'])}, below that subset's majority of {f1(pic.loc[('shared','speaker_split','majority'),'recall1'])}",
     "picture-ID lookup is 18.4 [15.1, 22.4] points above the majority baseline, more than any probe": check(
         all(lift("all", p)[0] < lift("all", "picture lookup")[0] for p in probes_all),
         "picture-ID lookup is " + ci(*lift("all", "picture lookup")) + " points above the majority baseline, more than any probe", "a probe beats the picture"),
     "the BiGRU over ZIPA hidden states, 7.5 [5.0, 10.0] points above it, and ZIPA phone bigrams, 6.0 [3.8, 8.1] points above": check(
         sorted(probes_all, key=lambda p: -lift("all", p)[0])[:2] == [ZH + "_gru", Z + "_phone_bigram"],
         "the BiGRU over ZIPA hidden states, " + ci(*lift("all", ZH + "_gru")) + " points above it, and ZIPA phone bigrams, " + ci(*lift("all", Z + "_phone_bigram")) + " points above",
         "the two best probes changed"),
     "The voice probe falls below the majority baseline, by 2.8 [0.4, 5.6] points": "The voice probe falls below the majority baseline, by " + below("all", "dense_ecapa_rebuild") + " points",
     "no lookup and no probe beats the majority baseline of 20.3; every lift is at or below zero": check(
         all(lift("shared", p)[0] <= 0 for p in refs_shared),
         f"no lookup and no probe beats the majority baseline of {f1(bench.loc[('shared','majority'),'recall1'])}; every lift is at or below zero", "a shared lift > 0"),
     "rule out a lift above 2.1 points for every trained probe": f"rule out a lift above {max(lift('shared', p)[2] for p in probes_shared):.1f} points for every trained probe",
     "The closest are the shuffled phone BiGRUs of ZIPA ($-$0.3 [$-$2.5, 2.1]) and W2V2 ($-$1.0 [$-$3.4, 1.6])": check(
         sorted(probes_shared, key=lambda p: -lift("shared", p)[0])[:2] == [Z + "_phone_shuffle", W + "_phone_shuffle"],
         "The closest are the shuffled phone BiGRUs of ZIPA (" + ci(*lift("shared", Z + "_phone_shuffle")) + ") and W2V2 (" + ci(*lift("shared", W + "_phone_shuffle")) + ")",
         "the two closest probes changed"),
     "ZIPA phone bigrams are at $-$1.8 [$-$4.9, 1.4] and the BiGRU over W2V2 hidden states at $-$2.7 [$-$5.6, 0.1]":
         "ZIPA phone bigrams are at " + ci(*lift("shared", Z + "_phone_bigram")) + " and the BiGRU over W2V2 hidden states at " + ci(*lift("shared", hb)),
     "one location covers a fifth of the test utterances": check(18 <= bench.loc[("shared", "majority"), "recall1"] <= 22,
                                                                 "one location covers a fifth of the test utterances", "not a fifth"),
     "Every probe beats its own predictions shuffled among speaker groups": check(
         all(perm.loc[("shared", p), "p_recall1"] < 0.05 for p in probes_shared if ("shared", p) in perm.index),
         "Every probe beats its own predictions shuffled among speaker groups", "a probe does not beat its shuffle"),
     "ZIPA phone bigrams reach 13.5 group Recall@1 against 8.0 shuffled": "ZIPA phone bigrams reach {:.1f} group Recall@1 against {:.1f} shuffled".format(*perm.loc[("shared", Z + "_phone_bigram"), ["group_recall1", "null_group_recall1"]]),
     "(11.4 against 8.0)": "({:.1f} against {:.1f})".format(*perm.loc[("shared", "dense_channel_rebuild"), ["group_recall1", "null_group_recall1"]]),
     "ZIPA phone bigrams still reach 13.5 against 9.3, and the BiGRU over W2V2 hidden states 13.6 against 10.0 (both $p < 0.001$)": check(
         max(cond.loc[("shared", Z + "_phone_bigram"), "p_recall1"], cond.loc[("shared", hb), "p_recall1"]) < 0.001,
         "ZIPA phone bigrams still reach {:.1f} against {:.1f}, and the BiGRU over W2V2 hidden states {:.1f} against {:.1f} (both $p < 0.001$)".format(
             *cond.loc[("shared", Z + "_phone_bigram"), ["group_recall1", "null_group_recall1"]], *cond.loc[("shared", hb), ["group_recall1", "null_group_recall1"]]),
         "p >= 0.001"),
     "that BiGRU is 53\\,km [9, 100] closer than the best constant location, the only probe on shared pictures whose interval excludes zero": check(
         [p for p in probes_shared if bench.loc[("shared", p), "km_vs_constant_lo"] > 0 or bench.loc[("shared", p), "km_vs_constant_hi"] < 0] == [hb],
         "that BiGRU is {:.0f}\\,km [{:.0f}, {:.0f}] closer than the best constant location, the only probe on shared pictures whose interval excludes zero".format(
             *bench.loc[("shared", hb), ["km_vs_constant", "km_vs_constant_lo", "km_vs_constant_hi"]]), "another km interval excludes zero"),
     "fall 2.5 to 16.7 points below the majority baseline": check((tr_lifts < 0).all(), f"fall {-tr_lifts.max():.1f} to {-tr_lifts.min():.1f} points below the majority baseline", "a transfer lift > 0"),
     # ---------------------------------------------------------------- release
     "45.5\\,$\\pm$\\,1.1 Recall@1 on the release, against the 45.7": "{:.1f}\\,$\\pm$\\,{:.1f} Recall@1 on the release, against the {:.1f}".format(*seed("tp_w2v2_official_char_gru_prism"), prism_tp),
     "the ECAPA voice probe reaches 55.1, the transcript matcher 58.9 and W2V2 phone bigrams 59.6":
         f"the ECAPA voice probe reaches {f1(seed('dense_ecapa_official_prism')[0])}, the transcript matcher {f1(odup.loc['nearest-neighbour transcript (1-NN)','all_recall1'])} and W2V2 phone bigrams {f1(seed('tp_w2v2_official_phone_bigram_prism')[0])}",
     "(19,731 rows)": f"({len(pd.read_parquet(R + 'official/splits_clean.parquet')):,} rows)",
     "into 375 pseudo-speakers": "into " + re.search(r"official: (\d+) pseudo-speakers", cal)[1] + " pseudo-speakers",
     "leaves the speakers of 2.1\\% of test utterances": "leaves the speakers of " + re.search(r"chosen threshold [\d.]+ \(rebuild true test leakage ([\d.]+)%", cal)[1] + "\\% of test utterances",
     "change the scores by at most 2.3 points": f"change the scores by at most {rel_change:.1f} points",
     "fall to between 3.4 and 9.6 Recall@1, around the majority baseline of 6.8":
         f"fall to between {new_rel.min():.1f} and {new_rel.max():.1f} Recall@1, around the majority baseline of {f1(ocl[(ocl.protocol=='speaker_split')&(ocl.probe=='majority')].recall1.iloc[0])}",
     # ---------------------------------------------------------------- RQ1
     "by 18.7 [15.4, 22.3] points under PRiSM's split and by 1.2 [$-$1.4, 3.9] with new speakers":
         "by " + ci(*o("prism", "tp_w2v2_official_phone_gru")[["diff", "lo", "hi"]]) + " points under PRiSM's split and by " + ci(*o("speaker_split", "tp_w2v2_official_phone_gru")[["diff", "lo", "hi"]]) + " with new speakers",
     "PRiSM's split is 3.3 for W2V2 and 4.0 for ZIPA": f"PRiSM's split is {f1(cpr(W+'_phone_gru_prism', W+'_phone_shuffle_prism')[0])} for W2V2 and {f1(cpr(Z+'_phone_gru_prism', Z+'_phone_shuffle_prism')[0])} for ZIPA",
     "With new speakers it is $-$2.8 [$-$5.7, $-$0.5] and 0.4 [$-$2.0, 2.6]":
         "With new speakers it is " + ci(*cpr(W+'_phone_gru_speaker_split', W+'_phone_shuffle_speaker_split')) + " and " + ci(*cpr(Z+'_phone_gru_speaker_split', Z+'_phone_shuffle_speaker_split')),
     "it is 0.0 and 1.3 with all pictures (for ZIPA, $p = 0.04$ unadjusted and $p = 0.32$ after Holm correction)":
         "it is {:.1f} and {:.1f} with all pictures (for ZIPA, $p = {:.2f}$ unadjusted and $p = {:.2f}$ after Holm correction)".format(
             pbm("all", W+"_phone_gru", W+"_phone_shuffle")[0], pbm("all", Z+"_phone_gru", Z+"_phone_shuffle")[0],
             bpair.loc[("all", Z+"_phone_gru", Z+"_phone_shuffle"), "recall1_p"], holm.loc[("all", Z+"_phone_gru", Z+"_phone_shuffle"), "recall1_p_holm"]),
     "BiGRU scores higher, by 4.1 points for W2V2 and 5.7 for ZIPA": check(
         all(bpair.loc[("shared", m+"_phone_gru", m+"_phone_shuffle"), "recall1_hi"] < 0 for m in (W, Z)),
         f"BiGRU scores higher, by {-pbm('shared', W+'_phone_gru', W+'_phone_shuffle')[0]:.1f} points for W2V2 and {-pbm('shared', Z+'_phone_gru', Z+'_phone_shuffle')[0]:.1f} for ZIPA",
         "shuffled not higher"),
     "unigrams by 4.8 [2.6, 6.9] points for W2V2 and 7.8 [5.4, 10.5] for ZIPA":
         "unigrams by " + ci(*cpr(W+'_phone_bigram_speaker_split', W+'_phone_unigram_speaker_split')) + " points for W2V2 and " + ci(*cpr(Z+'_phone_bigram_speaker_split', Z+'_phone_unigram_speaker_split')) + " for ZIPA",
     "the gain is 2.4 [1.3, 3.5] and 5.1 [3.9, 6.4] points with all pictures, and 0.2 [$-$1.3, 1.7] and 0.3 [$-$1.6, 2.5] on shared pictures":
         "the gain is {} and {} points with all pictures, and {} and {} on shared pictures".format(
             bp("all", W+"_phone_bigram", W+"_phone_unigram"), bp("all", Z+"_phone_bigram", Z+"_phone_unigram"),
             bp("shared", W+"_phone_bigram", W+"_phone_unigram"), bp("shared", Z+"_phone_bigram", Z+"_phone_unigram")),
     "rule out a bigram gain above 2.5 points": f"rule out a bigram gain above {max(pbm('shared', m+'_phone_bigram', m+'_phone_unigram')[2] for m in (W, Z)):.1f} points",
     "ZIPA phone bigrams save 21.0\\,kbits over the location prior under PRiSM's split and 7.9\\,kbits with new speakers":
         "ZIPA phone bigrams save {:.1f}\\,kbits over the location prior under PRiSM's split and {:.1f}\\,kbits with new speakers".format(
             mdl.loc["mdl_zipa_rebuild_phone_bigram_prism", "gain_over_prior"], mdl.loc["mdl_zipa_rebuild_phone_bigram_speaker_split", "gain_over_prior"]),
     "and all but four beat the channel-matched shuffle": check(len(cond_fail) == 4, "and all but four beat the channel-matched shuffle", f"{len(cond_fail)} fail"),
     "The exceptions are the prosody BiGRU under PRiSM's split (four seeds) and the phone BiGRUs with control labels (two seeds)": check(
         {c: n for c, n in cfg["seeds"].items() if n != 5} == {"prosody_gru_prism": 4, **{f"tp_{m}_rebuild_phone_gru_{q}_control": 2
                                                                for m in ("w2v2", "zipa") for q in ("prism", "speaker_split")}},
         "The exceptions are the prosody BiGRU under PRiSM's split (four seeds) and the phone BiGRUs with control labels (two seeds)",
         "seed counts changed"),
     "is $-$0.2 [$-$2.5, 2.1] points under PRiSM's split, $-$0.3 [$-$2.5, 1.9] with new speakers, 1.3 [$-$0.6, 2.8] on the benchmark with all pictures and 1.2 [$-$0.2, 2.8] on shared pictures":
         "is {} points under PRiSM's split, {} with new speakers, {} on the benchmark with all pictures and {} on shared pictures".format(
             ci(*cpr(hb+"_prism", WH+"_chunkshuffle_prism")), ci(*cpr(hb+"_speaker_split", WH+"_chunkshuffle_speaker_split")),
             bp("all", hb, WH+"_chunkshuffle"), bp("shared", hb, WH+"_chunkshuffle")),
     "changes its score by $-$1.1 [$-$2.6, 0.2]": "changes its score by " + ci(*cpr(WH+"_attn_pe_speaker_split", WH+"_attn_speaker_split")),
     "from 18.4 to 13.9, 12.7 and 9.9 for chunks of 200, 100 and 20\\,ms": "from {:.1f} to {:.1f}, {:.1f} and {:.1f} for chunks of 200, 100 and 20\\,ms".format(
         *(ts[k]["recall1"] for k in ("original", "shuffle_200ms", "shuffle_100ms", "shuffle_20ms"))),
     "scores 17.8 against 17.5 for the ordered one (five seeds)": check(
         cfg.loc[WH+"_chunkshuffle_speaker_split", "seeds"] == 5 == cfg.loc[hb+"_speaker_split", "seeds"],
         f"scores {f1(rmean(WH+'_chunkshuffle_speaker_split'))} against {f1(rmean(hb+'_speaker_split'))} for the ordered one (five seeds)", "seeds"),
     # ---------------------------------------------------------------- transcripts against hidden states
     "beats PRiSM's attention probe by 3.0 [1.9, 4.3] points for W2V2 and by 1.1 [0.0, 2.1] for ZIPA":
         f"beats PRiSM's attention probe by {bp('all', W+'_char_gru', WH+'_attn')} points for W2V2 and by {bp('all', Z+'_char_gru', ZH+'_attn')} for ZIPA",
     "beats the attention probe by 6.7 [4.8, 8.7] points for W2V2 and 5.7 [4.3, 7.2] for ZIPA, and by 4.4 [2.6, 6.7] for W2V2 on shared pictures":
         f"beats the attention probe by {bp('all', hb, WH+'_attn')} points for W2V2 and {bp('all', ZH+'_gru', ZH+'_attn')} for ZIPA, and by {bp('shared', hb, WH+'_attn')} for W2V2 on shared pictures",
     "same size beats it by 5.7 [3.0, 8.7]": "same size beats it by " + ci(*cpr(WH+"_transformer_speaker_split", WH+"_attn_speaker_split")),
     "The chunk-shuffled BiGRU also beats attention": check(
         all(bench.loc[(t, WH+"_chunkshuffle"), "recall1"] > bench.loc[(t, WH+"_attn"), "recall1"] for t in ("all", "shared"))
         and all(rmean(f"{WH}_chunkshuffle_{q}") > rmean(f"{WH}_attn_{q}") for q in ("prism", "speaker_split")),
         "The chunk-shuffled BiGRU also beats attention", "chunk-shuffled does not beat attention"),
     "hidden-state BiGRU scores 1.9 [0.6, 3.2] points above W2V2 phone bigrams (Holm-adjusted $p = 0.072$)":
         "hidden-state BiGRU scores {} points above W2V2 phone bigrams (Holm-adjusted $p = {:.3f}$)".format(flip(*pbm("all", W+"_phone_bigram", hb)), holm.loc[("all", W+"_phone_bigram", hb), "recall1_p_holm"]),
     "hidden-state BiGRU 1.5 [0.4, 2.7] points above ZIPA phone bigrams (Holm-adjusted $p = 0.072$). Neither difference survives Holm correction.":
         "hidden-state BiGRU {} points above ZIPA phone bigrams (Holm-adjusted $p = {:.3f}$). Neither difference survives Holm correction.".format(
             flip(*pbm("all", Z+"_phone_bigram", ZH+"_gru")), holm.loc[("all", Z+"_phone_bigram", ZH+"_gru"), "recall1_p_holm"])
         if min(holm.loc[("all", W+"_phone_bigram", hb), "recall1_p_holm"], holm.loc[("all", Z+"_phone_bigram", ZH+"_gru"), "recall1_p_holm"]) >= 0.05
         else "FALSE: a best-of-each difference survives Holm",
     "hidden-state BiGRU is 0.1 [$-$2.3, 3.0] points above W2V2 phone bigrams with new speakers and 3.1 [0.5, 5.5] above them under PRiSM's split":
         "hidden-state BiGRU is {} points above W2V2 phone bigrams with new speakers and {} above them under PRiSM's split".format(
             flip(*cpr(W+"_phone_bigram_speaker_split", hb+"_speaker_split")), flip(*cpr(W+"_phone_bigram_prism", hb+"_prism"))),
     "it is 0.6 [$-$1.1, 2.4] points above W2V2 phone bigrams ($p = 0.57$)":
         "it is {} points above W2V2 phone bigrams ($p = {:.2f}$)".format(flip(*pbm("shared", W+"_phone_bigram", hb)), bpair.loc[("shared", W+"_phone_bigram", hb), "recall1_p"]),
     "the shuffled phone BiGRU is the best W2V2 transcript probe, at 19.3 against 17.6": check(
         best_tp_shared == W + "_phone_shuffle",
         f"the shuffled phone BiGRU is the best W2V2 transcript probe, at {f1(bench.loc[('shared', best_tp_shared), 'recall1'])} against {f1(bench.loc[('shared', hb), 'recall1'])}",
         "best shared W2V2 transcript probe changed"),
     "the best transcript probe of the same recognizer, phone bigrams": check(
         max((p for p in probes_all if p.startswith(W)), key=lambda p: bench.loc[("all", p), "recall1"]) == W + "_phone_bigram"
         and max((p for p in probes_all if p.startswith(Z)), key=lambda p: bench.loc[("all", p), "recall1"]) == Z + "_phone_bigram",
         "the best transcript probe of the same recognizer, phone bigrams", "phone bigrams are not the best TP on the all track"),
     # ---------------------------------------------------------------- RQ2
     "We measured 26,033 single voiceless stops between vowels, from 3,003 speakers": "We measured {:,} single voiceless stops between vowels, from {:,} speakers".format(*map(int, re.search(r"tokens (\d+), speakers (\d+)", mm).groups())),
     "$\\times$1.14 [1.11, 1.18] as long": "$\\times${:.2f} [{:.2f}, {:.2f}] as long".format(*map(float, re.search(r"primary\).*?x([\d.]+) \(95% CI x([\d.]+) to x([\d.]+)", mm).groups())),
     "(median signal-to-noise ratio, SNR, 26.8\\,dB against 31.8\\,dB)": f"(median signal-to-noise ratio, SNR, {snr_med[0]}\\,dB against {snr_med[1]}\\,dB)",
     "from $\\times$1.23 [1.13, 1.35] in the noisiest fifth to $\\times$0.99 [0.94, 1.04] in the cleanest": f"from {band('fifth', '1')} in the noisiest fifth to {band('fifth', '5')} in the cleanest",
     "are $\\times$1.65 as long as single stops in both regions": check(f"{gem_hi.effect:.2f}" == f"{gem_hi.effect_haryana:.2f}", f"are $\\times${gem_hi.effect:.2f} as long as single stops in both regions", "regions differ"),
     "$\\times$1.44 in New Delhi's noisiest third": "$\\times${:.2f} in New Delhi's noisiest third".format(bands.loc[("geminate", "low"), "effect"]),
     "($\\times$1.07 [1.05, 1.09] longer per standard deviation of SNR) but not the Haryana ones ($\\times$0.98 [0.97, 0.99])":
         "($\\times${:.2f} [{:.2f}, {:.2f}] longer per standard deviation of SNR) but not the Haryana ones ($\\times${:.2f} [{:.2f}, {:.2f}])".format(
             *bands.loc[("slope", "Delhi"), ["effect", "lo", "hi"]], *bands.loc[("slope", "Haryana"), ["effect", "lo", "hi"]]),
     "for only 1.0\\% of the Haryana stops we measured and ZIPA for 1.9\\%": f"for only {100*dbl.loc[('w2v2','Haryana'),'doubled_share']:.1f}\\% of the Haryana stops we measured and ZIPA for {100*dbl.loc[('zipa','Haryana'),'doubled_share']:.1f}\\%",
     "(area under the ROC curve 0.73": f"(area under the ROC curve {dbl.loc[('w2v2','Haryana'),'auc_voi_predicts_doubling']:.2f}",
     "are not (0.46)": f"are not ({dbl.loc[('zipa','Haryana'),'auc_voi_predicts_doubling']:.2f})",
     "(1.00\\% against 1.17\\%, $p = 0.012$)": "({:.2f}\\% against {:.2f}\\%, $p = {:.3f}$)".format(*(lambda r: (100*r.haryana, 100*r.rest, r.p))(pd.read_csv(R+'dpr/w2v2_haryana_vs_rest.csv').iloc[0])),
     "(1.63\\% against 1.82\\%, $p = 0.30$)": "({:.2f}\\% against {:.2f}\\%, $p = {:.2f}$)".format(*(lambda r: (100*r.haryana, 100*r.rest, r.p))(pd.read_csv(R+'dpr/zipa_haryana_vs_rest.csv').iloc[0])),
     "(17.1\\% against 16.4--20.0\\% for W2V2, 20.0\\% against 18.2--22.4\\% for ZIPA)": claims["(17.1\\% against 16.4--20.0\\% for W2V2, 20.0\\% against 18.2--22.4\\% for ZIPA)"],
     # ---------------------------------------------------------------- RQ3
     "under both splits (4.8 Recall@1 with new speakers)": check(
         all(rmean(f"dense_prosody_rebuild_{q}") < bl("majority", q).recall1 for q in ("prism", "speaker_split")),
         f"under both splits ({f1(rmean('dense_prosody_rebuild_speaker_split'))} Recall@1 with new speakers)", "pooled prosody beats majority"),
     "(6.5 [4.0, 9.3] points below it with all pictures)": "(" + below("all", "dense_prosody_rebuild") + " points below it with all pictures)",
     "11.9\\,$\\pm$\\,1.8, against a majority baseline of 10.0":
         "{:.1f}\\,$\\pm$\\,{:.1f}, against a majority baseline of {:.1f}".format(*cfg.loc["prosody_gru_speaker_split", ["recall1_mean", "recall1_sd"]], bl("majority", "speaker_split").recall1),
     "the lift of its seed ensemble is 1.6 [$-$4.2, 7.2]": "the lift of its seed ensemble is " + ci(*cfg.loc["prosody_gru_speaker_split", ["lift_recall1", "lift_recall1_lo", "lift_recall1_hi"]]),
     "by 8.2 to 17.2\\,km in each of the five seeds, and every interval excludes zero": check(
         len(fk) == 5 and all(r.hi < 0 for r in fk),
         f"by {min(-r['diff'] for r in fk):.1f} to {max(-r['diff'] for r in fk):.1f}\\,km in each of the {words[str(len(fk))]} seeds, and every interval excludes zero", "a km interval includes zero"),
     "changes Recall@1 by $-$1.2 to $-$0.4 points, and every interval includes zero": check(
         all(r.lo < 0 < r.hi for r in fr),
         "changes Recall@1 by {} to {} points, and every interval includes zero".format(f1(min(r['diff'] for r in fr)), f1(max(r['diff'] for r in fr))).replace("-", "$-$"), "a Recall@1 interval excludes zero"),
     "by 5.1 to 12.9\\,km, and the interval excludes zero in three of the five seeds":
         f"by {min(-r['diff'] for r in fs):.1f} to {max(-r['diff'] for r in fs):.1f}\\,km, and the interval excludes zero in {words[str(sum(r.hi < 0 for r in fs))]} of the {words[str(len(fs))]} seeds",
     # ---------------------------------------------------------------- discussion, limitations, release
     "scores 20.5 with new speakers, against 17.5 for the last layer": f"scores {f1(rmean('rp_w2v2_rebuild_L2_gru_speaker_split'))} with new speakers, against {f1(rmean(hb+'_speaker_split'))} for the last layer",
     "The control task has two seeds for the phone BiGRUs": check(
         set(ctl[ctl.probe.str.contains("phone_gru")].seeds_control) == {2} and set(ctl[~ctl.probe.str.contains("phone_gru")].seeds_control) == {5},
         "The control task has two seeds for the phone BiGRUs", "control seed counts changed"),
     "scores 21.9 Recall@1 (mean error 417\\,km) and the W2V2 one 18.2 (449\\,km)":
         "scores {:.1f} Recall@1 (mean error {:.0f}\\,km) and the W2V2 one {:.1f} ({:.0f}\\,km)".format(rel_ckpt["zipa"]["recall1"], rel_ckpt["zipa"]["mean_km"], rel_ckpt["w2v2"]["recall1"], rel_ckpt["w2v2"]["mean_km"]),
     # ---------------------------------------------------------------- appendix
     "the probe falls below the majority baseline on the benchmark's shared pictures and with control labels": check(
         bench.loc[("shared", W+"_phone_bigram"), "recall1"] < bench.loc[("shared", "majority"), "recall1"]
         and ctrl.loc[W+"_phone_bigram_speaker_split", "control_recall1"] < ctrl.loc[W+"_phone_bigram_speaker_split", "control_majority"],
         "the probe falls below the majority baseline on the benchmark's shared pictures and with control labels", "not below"),
     "The median picture is described by a single speaker": check(
         pd.read_parquet(R + "benchmark/splits.parquet").groupby("image").speaker.nunique().median() == 1,
         "The median picture is described by a single speaker", "median speakers per picture is not 1"),
     "With new speakers the gap shrinks on every version of the data": check(all(
         (seed(f"{ob}_prism_clean")[0] - ocl[(ocl.protocol == "prism") & (ocl.probe == "majority")].recall1.iloc[0])
         > (seed(f"{ob}_speaker_split_clean")[0] - ocl[(ocl.protocol == "speaker_split") & (ocl.probe == "majority")].recall1.iloc[0])
         for ob in ["tp_w2v2_official_phone_bigram"]) and all(
         rmean(f"{W}_phone_bigram_prism{g}") - cfg.loc[f"{W}_phone_bigram_prism{g}", "maj_recall1"]
         > rmean(f"{W}_phone_bigram_speaker_split{g}") - cfg.loc[f"{W}_phone_bigram_speaker_split{g}", "maj_recall1"] for g in ("", "_generic"))
         and (ctrl.loc[f"{W}_phone_bigram_prism", "control_lift"] > ctrl.loc[f"{W}_phone_bigram_speaker_split", "control_lift"]),
         "With new speakers the gap shrinks on every version of the data", "a gap grows with new speakers"),
     "control labels (43.5 against a majority of 14.0)": "control labels ({:.1f} against a majority of {:.1f})".format(*cues.loc[("Rebuild, control labels", "prism"), ["lookup", "majority"]]),
     "four probes do not beat it at $p < 0.05$ (unadjusted), the W2V2 attention probe, the W2V2 phone BiGRU ($p = 0.052$), W2V2 phone unigrams and the prosody statistics": check(
         cond_fail == sorted(["dense_prosody_rebuild", WH + "_attn", W + "_phone_gru", W + "_phone_unigram"]),
         "four probes do not beat it at $p < 0.05$ (unadjusted), the W2V2 attention probe, the W2V2 phone BiGRU ($p = {:.3f}$), W2V2 phone unigrams and the prosody statistics".format(
             cond.loc[("shared", W + "_phone_gru"), "p_recall1"]), f"failing set is {cond_fail}"),
     "Under PRiSM's split only the voice embedding scores far above the control majority": check(
         ecapa_c.control_lift > 10 and ctl_prism.control_lift.max() < 2.5,
         "Under PRiSM's split only the voice embedding scores far above the control majority", "control lifts changed"),
     "every probe falls below the control majority": check((ctl_new.control_recall1 < ctl_new.control_majority).all(),
                                                           "every probe falls below the control majority", "a new-speaker control score is above"),
     "except ZIPA's 1.3 [0.1, 2.5] on the benchmark": "except ZIPA's " + bp("all", Z + "_phone_gru", Z + "_phone_shuffle") + " on the benchmark",
     "every difference whose interval excludes zero favours the shuffled BiGRU": check(
         [(m, t) for m in (W, Z) for t in ("rebuild", "all", "shared")
          if (lambda e: e[1] > 0)(cpr(f"{m}_phone_gru_speaker_split", f"{m}_phone_shuffle_speaker_split") if t == "rebuild"
                                   else pbm(t, f"{m}_phone_gru", f"{m}_phone_shuffle"))] == [(Z, "all")],
         "every difference whose interval excludes zero favours the shuffled BiGRU", "exceptions changed"),
     "The shared-picture track also has a third of the training data": check(
         0.28 < int(sh[1]) / int(re.search(r"all: (\d+) utterances", brep)[1]) < 0.38,
         "The shared-picture track also has a third of the training data", "not a third"),
     "1.0 points for W2V2 and 4.0 for ZIPA (not paired)": "{:.1f} points for W2V2 and {:.1f} for ZIPA (not paired)".format(
         *(tra.loc[f"{m}_phone_bigram", "recall1"] - tra.loc[f"{m}_phone_unigram", "recall1"] for m in (W, Z))),
     "(sd 3.0 under PRiSM's split, against 0.8 for W2V2 phone bigrams)": "(sd {:.1f} under PRiSM's split, against {:.1f} for W2V2 phone bigrams)".format(
         cfg.loc[hb + "_prism", "recall1_sd"], cfg.loc[W + "_phone_bigram_prism", "recall1_sd"]),
     "it is 0.4 points below phone bigrams under PRiSM's split": f"it is {rmean(W + '_phone_bigram_prism') - rmean(hb + '_prism'):.1f} points below phone bigrams under PRiSM's split",
     "(seed 42) scores 21.9 Recall@1": "(seed 42) scores {:.1f} Recall@1".format(rel_ckpt["zipa"]["recall1"]),
     "the five-seed means are 21.3 and 17.8": f"the five-seed means are {f1(rmean(Z + '_phone_bigram_speaker_split'))} and {f1(rmean(W + '_phone_bigram_speaker_split'))}",
     "(all 22,551 recordings and labels)": f"(all {len(sp):,} recordings and labels)",
     # ---------------------------------------------------------------- captions
     "trained probes show the mean over five seeds": check(
         all(cfg.loc[c, "seeds"] == 5 for c in ("dense_ecapa_rebuild_prism", Z+"_phone_bigram_prism", hb+"_prism", W+"_char_gru_prism")),
         "trained probes show the mean over five seeds", "seeds"),
     "(mean $\\pm$ sd over five seeds; four for the prosody BiGRU under PRiSM's split)": check(
         cfg.loc["prosody_gru_prism", "seeds"] == 4 and cfg.loc["prosody_gru_speaker_split", "seeds"] == 5,
         "(mean $\\pm$ sd over five seeds; four for the prosody BiGRU under PRiSM's split)", "prosody seed counts changed"),
     "out-of-fold predictions (three seeds per fold)": check(all(bench.loc[i, "seeds_per_fold"] == 3 for i in bench.index if bench.loc[i, "kind"] == "probe"),
                                                           "out-of-fold predictions (three seeds per fold)", "seeds per fold"),
     "$p$ is one-sided from 2,000 shuffles": f"$p$ is one-sided from {n_perm:,} shuffles",
     "Order-aware probes are within 10\\% of the attention probe's": f"Order-aware probes are within {100*tol:.0f}\\% of the attention probe's",
     "saves the first 600 clips of each of a district's four shards under the same 600 file names": check(
         "4 shards per district, 600 utterances per shard" in open(ROOT / "docs" / "data.md").read(),
         "saves the first 600 clips of each of a district's four shards under the same 600 file names", "shard recipe changed"),
     "A BiGRU over W2V2's layer 2 scores": check("rp_w2v2_rebuild_L2_gru_speaker_split" in cfg.index, "A BiGRU over W2V2's layer 2 scores", "no layer-2 run"),
    }
    claims = FINAL_EXTRA

bad = 0
for printed, computed in claims.items():
    inflat = printed in flat
    ok = inflat and printed == computed
    if not ok:
        bad += 1
        print(("MISMATCH" if inflat else "NOT IN TEXT"), "|", printed, "| computed:", computed)
pending = len(re.findall(r"\\pending\{", tex))   # uses only: the definition is \newcommand{\pending}[1]{...}
for inc in re.findall(r"\\input\{(tables/[^}]+)\}", tex):   # generated tables write \pending while their runs are missing
    f = Path(args.tex).parent / (inc if inc.endswith(".tex") else inc + ".tex")
    if f.exists() and "\\pending{" in f.read_text():
        pending += 1
        print(f"pending marker in {inc}")
if pending:
    print(f"{pending} \\pending markers left in {Path(args.tex).name}")
print(f"{len(claims) - bad} of {len(claims)} report numbers match results/")
sys.exit(1 if bad or pending else 0)
