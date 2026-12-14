# -*- coding: utf-8 -*-
"""
EXP 1  (CPU only, no internet needed)
  A) Stylometric ablation: which feature groups drive the RAID result?
  B) Hinglish control: is the 96.3% false-positive rate about LANGUAGE or about FORMAT (lowercase, no punctuation)?
Run:  open this file in IDLE -> Run -> Run Module (F5).  Needs clean_sample.csv.gz from your earlier run.
"""
import re, string
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sieve_common import *

# 23 stylometric features in raid_pipeline.stylo(), by column index
GROUPS = {
    "length":            [0, 1],
    "lexical":           [2, 3, 18],
    "sentence_shape":    [4, 5, 6],
    "punctuation":       [7, 8, 9, 10, 11, 12, 13, 14, 15],
    "digits_and_case":   [16, 17],
    "format_artefacts":  [19, 21, 22],   # newlines, non-ASCII, space-before-punctuation
    "redundancy":        [20],           # compression ratio
}
ALL = list(range(23))


def sentences(texts, min_w=6, max_w=60):
    out = []
    for t in texts:
        for s in re.split(r"(?<=[.!?])\s+", t.replace("\n", " ")):
            s = s.strip(); n = len(s.split())
            if min_w <= n <= max_w:
                out.append(s)
    return list(dict.fromkeys(out))


def normalise(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def match_lengths(pool, lengths, rng):
    by_len = {}
    for s in pool:
        by_len.setdefault(len(s.split()), []).append(s)
    keys = sorted(by_len)
    out = []
    for L in lengths:
        cand = by_len.get(L, []) + by_len.get(L - 1, []) + by_len.get(L + 1, [])
        if not cand:
            k = min(keys, key=lambda x: abs(x - L)); cand = by_len[k]
        out.append(cand[rng.randint(len(cand))])
    return out


def score_set(det, texts, tau):
    p, parts = det.fused(texts)
    k = int((p >= tau).sum()); n = len(p)
    return dict(n=n, fpr_at_tau=round(k / n, 4), fpr_ci95=wilson(k, n), fpr_at_0_5=round(float((p >= .5).mean()), 4),
                mean_score=round(float(p.mean()), 4),
                mean_word=round(float(parts["word"].mean()), 4), mean_char=round(float(parts["char"].mean()), 4),
                mean_stylo=round(float(parts["stylo"].mean()), 4))


def main():
    check_files(CLEAN_CSV, HING_TXT)
    clean = load_clean(); tr, te = split(clean)
    log("clean sample", len(clean), "| train", len(tr), "| test", len(te))
    det, tau = get_detector(tr, te)
    pf, parts = det.fused(te.text)
    base = rank_metrics(te.ai, pf)
    log("sanity check, fused on RAID test:", base, "(first run: AUC 0.991, TPR@5%FPR 0.962)")
    res = dict(tau=tau, baseline_fused=base)

    # ---------------------------------------------------------------- A. ablation
    log("A) stylometric ablation. Computing features (a few minutes)...")
    xtr_p, xte_p = os.path.join(RESULTS_DIR, "exp1_Xtr.npy"), os.path.join(RESULTS_DIR, "exp1_Xte.npy")
    if os.path.exists(xtr_p) and os.path.exists(xte_p):
        Xtr, Xte = np.load(xtr_p), np.load(xte_p)
        if len(Xtr) != len(tr) or len(Xte) != len(te):
            Xtr = Xte = None
    else:
        Xtr = Xte = None
    if Xtr is None:
        Xtr, Xte = rp.stylo(tr.text), rp.stylo(te.text)
        np.save(xtr_p, Xtr); np.save(xte_p, Xte)
    configs = [("all_23_features", ALL)]
    for g, cols in GROUPS.items():
        configs.append(("drop_" + g, [c for c in ALL if c not in cols]))
    configs.append(("drop_length+format_artefacts", [c for c in ALL if c not in GROUPS["length"] + GROUPS["format_artefacts"]]))
    for g, cols in GROUPS.items():
        configs.append(("only_" + g, cols))
    abl = {}
    t0 = time.time()
    for i, (name, cols) in enumerate(configs):
        gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(Xtr[:, cols], tr.ai)
        s = gb.predict_proba(Xte[:, cols])[:, 1]
        f = rp.W_WORD * parts["word"] + rp.W_CHAR * parts["char"] + rp.W_STY * s
        abl[name] = dict(n_features=len(cols), stylo=rank_metrics(te.ai, s), fused=rank_metrics(te.ai, f))
        el = time.time() - t0
        log("  [%d/%d] %-30s stylo AUC %.3f | fused AUC %.3f | elapsed %s | left ~%s" % (
            i + 1, len(configs), name, abl[name]["stylo"]["auc"], abl[name]["fused"]["auc"], fmt(el),
            fmt(el / (i + 1) * (len(configs) - i - 1))))
    res["ablation"] = abl
    save_json("exp1_results.json", res)

    # ---------------------------------------------------------------- B. Hinglish control
    log("B) Hinglish control")
    hing = rp.load_hing(HING_TXT)
    lengths = hing.text.str.split().str.len().tolist()
    pool = sentences(te.text[te.ai == 0])
    log("English human sentences available (from held-out RAID humans):", len(pool))
    rng = np.random.RandomState(0)
    m_orig = match_lengths(pool, lengths, rng)
    m_norm = [normalise(s) for s in m_orig]
    ctl = {
        "hinglish_human": score_set(det, hing.text.tolist(), tau),
        "english_human_normalised": score_set(det, m_norm, tau),
        "english_human_original_format": score_set(det, m_orig, tau),
    }
    res["hinglish_control"] = ctl
    res["hinglish_control_note"] = ("english sets are length-matched to the Hinglish sentences and drawn from held-out RAID human texts; "
                                    "'normalised' = lowercase + no punctuation, the same format as the Hinglish data")
    save_json("exp1_results.json", res)

    # ---------------------------------------------------------------- summary
    L = ["tau (5%% FPR on RAID test humans) = %.4f" % tau,
         "baseline fused on RAID test: AUC %.3f, TPR@5%%FPR %.3f" % (base["auc"], base["tpr_at_5fpr"]), "",
         "A) STYLOMETRIC ABLATION (RAID test, n=%d)" % len(te),
         "%-32s %9s %9s %9s %9s" % ("setting", "styAUC", "styTPR5", "fusAUC", "fusTPR5")]
    for k, v in abl.items():
        L.append("%-32s %9.3f %9.3f %9.3f %9.3f" % (k, v["stylo"]["auc"], v["stylo"]["tpr_at_5fpr"], v["fused"]["auc"], v["fused"]["tpr_at_5fpr"]))
    L += ["", "B) HINGLISH CONTROL (false-positive rate on HUMAN text, RAID-trained detector)",
          "%-32s %6s %9s %17s %8s %7s %7s %7s" % ("set", "n", "FPR@tau", "95% CI", "FPR@.5", "word", "char", "stylo")]
    for k, v in ctl.items():
        L.append("%-32s %6d %9.3f %17s %8.3f %7.3f %7.3f %7.3f" % (k, v["n"], v["fpr_at_tau"], str(v["fpr_ci95"]), v["fpr_at_0_5"],
                                                                   v["mean_word"], v["mean_char"], v["mean_stylo"]))
    add_summary("EXP1 SUMMARY (copy this block into the chat)", L)
    pack()
    log("EXP1 done in", fmt(time.time() - T0))


if __name__ == "__main__":
    main()
