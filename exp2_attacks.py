# -*- coding: utf-8 -*-
"""
EXP 2  (CPU only, no internet needed)
  Re-draws the adversarial test set from the big RAID train.csv with many more ATTACKED HUMAN texts per attack
  (target 700, paper needs >= 500) and ONLY from source documents the detector never saw in training.
  Reports recall and false-positive rate with 95% confidence intervals.
Run:  F5 in IDLE.  Reads train.csv (about 11 GB) once, roughly 7-15 minutes. Do not close IDLE.
"""
import numpy as np
import pandas as pd
from sieve_common import *

N_HUMAN_PER_ATTACK = 700
N_AI_PER_ATTACK = 400
CHUNK = 40000
RESAMPLE = False        # set True to force re-reading train.csv even if a saved sample exists


def stream_attacks(train_groups):
    check_files(RAID_TRAIN_CSV)
    hdr = pd.read_csv(RAID_TRAIN_CSV, nrows=0, encoding="utf-8", encoding_errors="replace").columns.tolist()
    cm = rp.find_cols(hdr)
    if not cm["text"] or not cm["model"] or not cm["attack"]:
        raise SystemExit("Cannot find text/model/attack columns. Columns: %s" % hdr)
    if not cm["source"]:
        log("WARNING: no source_id column, cannot exclude training sources. Results may be optimistic.")
    use = [v for v in cm.values() if v]
    rng = np.random.RandomState(7)
    pool = None
    seen = 0; kept = 0
    total = os.path.getsize(RAID_TRAIN_CSV); fh = open(RAID_TRAIN_CSV, "rb"); t0 = time.time()
    rd = pd.read_csv(fh, usecols=use, chunksize=CHUNK, dtype=str, keep_default_na=False, na_values=[""],
                     encoding="utf-8", encoding_errors="replace")
    for i, ch in enumerate(rd):
        txt = ch[cm["text"]].fillna("").str.replace("\x00", "", regex=False).str.strip()
        ch[cm["text"]] = txt
        att = ch[cm["attack"]].fillna("none").str.lower()
        ch = ch[(txt.str.len() > 20) & (~att.isin(["none", ""]))].copy()
        seen += len(ch)
        if cm["source"] and len(ch):
            ch = ch[~ch[cm["source"]].isin(train_groups)].copy()
        if len(ch):
            human = ch[cm["model"]].fillna("NA").str.lower() == "human"
            ch["_h"] = human.values
            ch["_att"] = ch[cm["attack"]].str.lower()
            ch["_cell"] = ch["_att"] + "|" + np.where(ch["_h"], "H", "A")
            ch["_cap"] = np.where(ch["_h"], N_HUMAN_PER_ATTACK, N_AI_PER_ATTACK)
            ch["_k"] = rng.rand(len(ch))
            ch = ch.rename(columns={cm["text"]: "text", cm["model"]: "model"})
            ch = ch[["text", "model", "_h", "_att", "_cell", "_cap", "_k"] + ([cm["source"]] if cm["source"] else [])]
            pool = ch if pool is None else pd.concat([pool, ch], ignore_index=True)
            pool = pool.sort_values("_k")
            pool = pool[pool.groupby("_cell").cumcount() < pool["_cap"]]
            kept = len(pool)
        if i % 3 == 0:
            pct = min(fh.tell() / total, 0.999); el = time.time() - t0
            log("  reading train.csv: %5.1f%% | elapsed %s | left ~%s | attacked rows seen %s | kept %d" % (
                pct * 100, fmt(el), fmt(el / max(pct, 1e-6) * (1 - pct)), format(seen, ","), kept))
    fh.close()
    pool = pool.copy()
    pool["ai"] = (~pool["_h"]).astype(int)
    pool["attack"] = pool["_att"]
    pool["text"] = pool["text"].str.slice(0, 6000)
    pool = pool.drop_duplicates("text")[["text", "ai", "attack", "model"]].reset_index(drop=True)
    return pool


def main():
    clean = load_clean(); tr, te = split(clean)
    det, tau = get_detector(tr, te)
    pf, _ = det.fused(te.text)
    clean_recall = float((pf[te.ai.values == 1] >= tau).mean())
    clean_fpr = float((pf[te.ai.values == 0] >= tau).mean())
    log("clean test: AI recall at tau = %.3f, human FPR at tau = %.3f" % (clean_recall, clean_fpr))

    sp = os.path.join(RESULTS_DIR, "exp2_adv_sample.csv.gz")
    if os.path.exists(sp) and not RESAMPLE:
        log("Reusing saved attacked sample:", sp)
        adv = pd.read_csv(sp, keep_default_na=False, na_values=[])
        adv["ai"] = adv["ai"].astype(int)
    else:
        log("Streaming train.csv for attacked texts (held-out sources only)...")
        adv = stream_attacks(set(tr["group"].astype(str)))
        adv.to_csv(sp, index=False, compression="gzip")
    log("attacked sample:", len(adv), "texts,", int((adv.ai == 0).sum()), "human")

    log("Scoring...")
    p, _ = det.fused(adv.text.tolist()); adv["p"] = p
    out = {}
    for k, g in adv.groupby("attack"):
        a = g[g.ai == 1]; h = g[g.ai == 0]
        ka = int((a.p >= tau).sum()); kh = int((h.p >= tau).sum())
        out[str(k)] = dict(n_ai=len(a), n_human=len(h),
                           ai_recall=round(ka / max(len(a), 1), 4), ai_recall_ci95=wilson(ka, len(a)),
                           human_fpr=round(kh / max(len(h), 1), 4), human_fpr_ci95=wilson(kh, len(h)))
    res = dict(tau=tau, clean_ai_recall=clean_recall, clean_human_fpr=clean_fpr, attacks=out,
               note="attacked texts come only from RAID source documents NOT used to train the detector")
    save_json("exp2_results.json", res)

    L = ["tau = %.4f | clean AI recall %.1f%% | clean human FPR %.1f%%" % (tau, clean_recall * 100, clean_fpr * 100), "",
         "%-24s %6s %9s %16s %6s %9s %16s" % ("attack", "n_AI", "recall", "95% CI", "n_hum", "hum FPR", "95% CI")]
    for k, v in sorted(out.items(), key=lambda kv: kv[1]["ai_recall"]):
        L.append("%-24s %6d %8.1f%% %16s %6d %8.1f%% %16s" % (k, v["n_ai"], v["ai_recall"] * 100, str(v["ai_recall_ci95"]),
                                                              v["n_human"], v["human_fpr"] * 100, str(v["human_fpr_ci95"])))
    add_summary("EXP2 SUMMARY (copy this block into the chat)", L)
    pack()
    log("EXP2 done in", fmt(time.time() - T0))


if __name__ == "__main__":
    main()
