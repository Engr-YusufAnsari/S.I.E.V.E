# -*- coding: utf-8 -*-
"""
EXP 3  (needs internet ONCE to download two small models, about 1 GB total; CPU only)
  Compares your fused detector with two published pretrained baselines on the SAME texts:
    - RoBERTa-base OpenAI GPT-2 output detector  (Solaiman et al., the paper's ref for the GPT-2 detector)
    - GPT-2 small likelihood score and log-rank score (zero-shot, GLTR style)
  Test sets: balanced samples from RAID test split, MAGE, HC3.
Install first (Command Prompt, NOT inside IDLE):   python -m pip install torch transformers
Run:  F5 in IDLE.  Expect 20-60 minutes on a laptop CPU. Lower the N_* numbers below to go faster.
"""
import os
import numpy as np
import pandas as pd
from sieve_common import *

N_RAID, N_MAGE, N_HC3 = 2000, 1500, 1500     # texts per dataset (half human, half AI). Lower = faster.
MAX_TOK = 256                                  # tokens read per text
BATCH = 8
ROBERTA_ID = "openai-community/roberta-base-openai-detector"
GPT2_ID = "gpt2"
DRYRUN = os.environ.get("SIEVE_DRYRUN") == "1"  # test mode used only for debugging the script


def balanced(df, n, seed=0):
    h = df[df.ai == 0]; a = df[df.ai == 1]; k = min(n // 2, len(h), len(a))
    out = pd.concat([h.sample(k, random_state=seed), a.sample(k, random_state=seed)])
    out = out[out.text.str.strip().str.len() > 20]
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)[["text", "ai"]]


def build_models():
    if DRYRUN:
        return None
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
    except ImportError as e:
        raise SystemExit("Could not import torch/transformers.\nReal error: %r\nThis IDLE runs Python at: %s\n"
                         "If pip installed into a different Python, run in Command Prompt:\n"
                         "  \"%s\" -m pip install torch transformers" % (e, sys.executable, sys.executable.replace("pythonw.exe", "python.exe")))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    log("Downloading/loading RoBERTa detector (first run downloads about 500 MB)...")
    rt = AutoTokenizer.from_pretrained(ROBERTA_ID)
    rm = AutoModelForSequenceClassification.from_pretrained(ROBERTA_ID).eval()
    log("RoBERTa labels:", rm.config.id2label)
    log("Downloading/loading GPT-2 small (first run downloads about 550 MB)...")
    gt = AutoTokenizer.from_pretrained(GPT2_ID); gt.pad_token = gt.eos_token
    gm = AutoModelForCausalLM.from_pretrained(GPT2_ID).eval()
    return dict(torch=torch, rt=rt, rm=rm, gt=gt, gm=gm)


def fake_idx(id2label):
    for i, l in id2label.items():
        if str(l).lower() in ("fake", "ai", "machine", "generated", "label_0_fake"):
            return int(i)
    return None


def run_roberta(M, texts, fidx):
    torch = M["torch"]; out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            enc = M["rt"](texts[i:i + BATCH], return_tensors="pt", truncation=True, max_length=MAX_TOK, padding=True)
            pr = torch.softmax(M["rm"](**enc).logits, -1)[:, fidx]
            out += pr.tolist()
    return np.array(out)


def run_gpt2(M, texts):
    torch = M["torch"]; ll = []; lr = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            enc = M["gt"](texts[i:i + BATCH], return_tensors="pt", truncation=True, max_length=MAX_TOK, padding=True)
            lp = torch.log_softmax(M["gm"](**enc).logits[:, :-1], -1)
            tgt = enc.input_ids[:, 1:]
            tl = lp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            m = enc.attention_mask[:, 1:].float()
            rank = (lp > tl.unsqueeze(-1)).sum(-1).float() + 1.0
            den = m.sum(1).clamp(min=1)
            ll += ((tl * m).sum(1) / den).tolist()
            lr += (-(torch.log(rank) * m).sum(1) / den).tolist()
    return np.array(ll), np.array(lr)


def progress(label, i, n, t0):
    el = time.time() - t0
    log("  %s %d/%d | elapsed %s | left ~%s" % (label, i, n, fmt(el), fmt(el / max(i, 1) * (n - i))))


def score_chunked(fn, texts, label):
    """call fn on slices of 200 texts so progress and ETA are visible"""
    t0 = time.time(); parts = []
    for i in range(0, len(texts), 200):
        parts.append(fn(texts[i:i + 200])); progress(label, min(i + 200, len(texts)), len(texts), t0)
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate([p[j] for p in parts]) for j in range(len(parts[0])))
    return np.concatenate(parts)


def main():
    check_files(CLEAN_CSV)
    clean = load_clean(); tr, te = split(clean)
    det, tau = get_detector(tr, te)

    sets = {}
    sets["RAID_test"] = balanced(te, N_RAID)
    if os.path.exists(MAGE_CSV):
        sets["MAGE"] = balanced(rp.load_mage(MAGE_CSV), N_MAGE)
    else:
        log("MAGE file missing, skipping:", MAGE_CSV)
    if os.path.exists(HC3_JSONL):
        sets["HC3"] = balanced(rp.load_hc3(HC3_JSONL), N_HC3)
    else:
        log("HC3 file missing, skipping:", HC3_JSONL)
    if DRYRUN:
        sets = {k: v.head(60) for k, v in sets.items()}
    for k, v in sets.items():
        log("set %-10s n=%d (human %d, AI %d)" % (k, len(v), (v.ai == 0).sum(), (v.ai == 1).sum()))

    M = build_models()
    fidx = None; flipped = False; res = dict(note="balanced samples; same texts for every method", roberta_flipped=False)
    if M is not None:
        res["roberta_labels"] = {str(k): v for k, v in M["rm"].config.id2label.items()}
        fidx = fake_idx(M["rm"].config.id2label)
        if fidx is None:
            fidx = 0
            log("Could not tell which RoBERTa label means AI. Will check orientation on a pilot from the TRAINING split.")
        pilot = balanced(tr, 200, seed=1)
        pp = run_roberta(M, pilot.text.tolist(), fidx)
        pa = roc_auc_score(pilot.ai, pp)
        log("RoBERTa pilot AUC on training-split sample: %.3f" % pa)
        if pa < 0.5:
            flipped = True; res["roberta_flipped"] = True
            log("Pilot AUC below 0.5, so the label order is inverted. Flipping the score.")

    scores = {}; rows = []
    for name, df in sets.items():
        texts = df.text.tolist(); y = df.ai.values
        log("=== %s ===" % name)
        f, _ = det.fused(texts)
        methods = {"SIEVE_fused_RAIDtrained": f}
        if DRYRUN:
            rng = np.random.RandomState(0)
            methods["RoBERTa_OpenAI"] = rng.rand(len(y)); methods["GPT2_loglik"] = rng.rand(len(y)); methods["GPT2_logrank"] = rng.rand(len(y))
        else:
            rb = score_chunked(lambda t: run_roberta(M, t, fidx), texts, "RoBERTa")
            methods["RoBERTa_OpenAI"] = (1 - rb) if flipped else rb
            ll, lr = score_chunked(lambda t: run_gpt2(M, t), texts, "GPT-2")
            methods["GPT2_loglik"] = ll; methods["GPT2_logrank"] = lr
        res[name] = {}
        for mname, s in methods.items():
            res[name][mname] = rank_metrics(y, s)
            scores[(name, mname)] = s
            log("  %-26s AUC %.3f | TPR@5%%FPR %.3f" % (mname, res[name][mname]["auc"], res[name][mname]["tpr_at_5fpr"]))
        save_json("exp3_results.json", res)
        raw = pd.DataFrame({"y": y}); 
        for mname, s in methods.items(): raw[mname] = s
        raw.to_csv(os.path.join(RESULTS_DIR, "exp3_scores_%s.csv.gz" % name), index=False, compression="gzip")

    L = ["Balanced samples, same texts for all methods. RAID_test = in-distribution for SIEVE; MAGE and HC3 = cross-dataset for SIEVE.",
         "%-11s %-26s %7s %9s" % ("dataset", "method", "AUC", "TPR@5FPR")]
    for name in sets:
        for mname, v in res[name].items():
            L.append("%-11s %-26s %7.3f %9.3f" % (name, mname, v["auc"], v["tpr_at_5fpr"]))
    if M is not None:
        L.append("RoBERTa labels: %s | flipped: %s" % (res.get("roberta_labels"), res["roberta_flipped"]))
    add_summary("EXP3 SUMMARY (copy this block into the chat)", L)
    pack()
    log("EXP3 done in", fmt(time.time() - T0))


if __name__ == "__main__":
    main()
