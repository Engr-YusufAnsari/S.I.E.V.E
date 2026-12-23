# -*- coding: utf-8 -*-
"""
EXP 4  (GPU recommended; run through RUN_EXP4_GPU.bat)
Adds two STRONGER zero-shot detectors and the TweepFake benchmark (real social-media text):
  - Binoculars-style score: observer = Qwen2.5 base, performer = Qwen2.5 instruct (same size)
  - Fast-DetectGPT (analytic criterion, one Qwen2.5 base model for sampling and scoring)
  - RoBERTa GPT-2 detector, GPT-2 log-likelihood, GPT-2 log-rank (re-run for the new data)
  - SIEVE fused detector trained on RAID, and (TweepFake only) trained on TweepFake train
Same balanced samples as exp3 for RAID, MAGE and HC3. TweepFake is used only if you downloaded it
(see README_RUN.txt). Model size is chosen from your VRAM: >=14 GB 3B pair, >=7 GB 1.5B pair, else 0.5B pair.
These are smaller than the original Binoculars pair (Falcon-7B); the paper says so.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from sieve_common import *
from exp3_pretrained import balanced

FORCE_TIER = None            # set to "0.5B", "1.5B" or "3B" to override the automatic choice
MAX_TOK = 256
DRYRUN = os.environ.get("SIEVE_DRYRUN") == "1"
ROBERTA_ID = "openai-community/roberta-base-openai-detector"
GPT2_ID = "gpt2"


def read_gpu():
    p = os.path.join(CODE_DIR, "gpu_info.json")
    if os.path.exists(p):
        try:
            return json.load(open(p))
        except Exception:
            pass
    return dict(device="cpu", vram_gb=0, name="cpu")


GPU = read_gpu()
DEVICE = GPU["device"]


def pick_tier():
    if FORCE_TIER:
        return FORCE_TIER
    if DEVICE != "cuda":
        return "0.5B"
    v = GPU.get("vram_gb", 0)
    return "3B" if v >= 14 else ("1.5B" if v >= 7 else "0.5B")


TIER = pick_tier()
BASE_ID = "Qwen/Qwen2.5-%s" % TIER
INST_ID = "Qwen/Qwen2.5-%s-Instruct" % TIER
if DEVICE == "cuda":
    N = dict(RAID_test=2000, MAGE=1500, HC3=1500, TweepFake=2000)
    BATCH = 8 if TIER == "0.5B" else 4
else:
    N = dict(RAID_test=400, MAGE=400, HC3=400, TweepFake=400)
    BATCH = 4


# ------------------------------------------------------------------ scoring functions
def make_scorers():
    import torch
    from transformers import (AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification)
    dev = DEVICE
    if dev == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dt = torch.float32
        torch.set_num_threads(max(1, os.cpu_count() or 1))

    def load_lm(name):
        try:
            m = AutoModelForCausalLM.from_pretrained(name, dtype=dt)
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt)
        return m.to(dev).eval()

    def enc(tok, batch):
        return tok(batch, return_tensors="pt", truncation=True, max_length=MAX_TOK, padding=True).to(dev)

    S = {}
    # ---- Binoculars-style + Fast-DetectGPT (Qwen pair)
    log("Loading %s (observer/base) and %s (performer/instruct)..." % (BASE_ID, INST_ID))
    qt = AutoTokenizer.from_pretrained(BASE_ID); qt.padding_side = "right"
    if qt.pad_token is None:
        qt.pad_token = qt.eos_token
    base = load_lm(BASE_ID); inst = load_lm(INST_ID)

    @torch.no_grad()
    def qwen_scores(texts):
        fdg, bino = [], []
        for i in range(0, len(texts), BATCH):
            e = enc(qt, texts[i:i + BATCH])
            ids, am = e["input_ids"], e["attention_mask"]
            lo_b = base(**e).logits
            lo_i = inst(**e).logits
            for j in range(ids.shape[0]):
                n = int(am[j].sum())
                if n < 4:
                    fdg.append(0.0); bino.append(0.0); continue
                tgt = ids[j, 1:n]
                lpb = torch.log_softmax(lo_b[j, :n - 1].float(), -1)
                pb = lpb.exp()
                ll = lpb.gather(1, tgt[:, None]).squeeze(1)
                mu = (pb * lpb).sum(-1)
                var = (pb * lpb * lpb).sum(-1) - mu * mu
                fdg.append(float((ll.sum() - mu.sum()) / torch.sqrt(var.sum().clamp(min=1e-8))))
                lpi = torch.log_softmax(lo_i[j, :n - 1].float(), -1)
                ppl = -(lpi.gather(1, tgt[:, None]).squeeze(1)).mean()
                xppl = -(pb * lpi).sum(-1).mean()
                bino.append(float(-(ppl / xppl)))      # negative: HIGHER means more machine-like
        return np.array(fdg), np.array(bino)
    S["qwen"] = qwen_scores

    # ---- GPT-2 likelihood and log-rank
    gt = AutoTokenizer.from_pretrained(GPT2_ID); gt.pad_token = gt.eos_token; gt.padding_side = "right"
    gm = load_lm(GPT2_ID)

    @torch.no_grad()
    def gpt2_scores(texts):
        ll, lr = [], []
        for i in range(0, len(texts), BATCH):
            e = enc(gt, texts[i:i + BATCH])
            lp = torch.log_softmax(gm(**e).logits[:, :-1].float(), -1)
            tgt = e["input_ids"][:, 1:]
            tl = lp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
            m = e["attention_mask"][:, 1:].float()
            rank = (lp > tl.unsqueeze(-1)).sum(-1).float() + 1.0
            den = m.sum(1).clamp(min=1)
            ll += ((tl * m).sum(1) / den).tolist()
            lr += (-(torch.log(rank) * m).sum(1) / den).tolist()
        return np.array(ll), np.array(lr)
    S["gpt2"] = gpt2_scores

    # ---- RoBERTa GPT-2 output detector
    rt = AutoTokenizer.from_pretrained(ROBERTA_ID)
    try:
        rm = AutoModelForSequenceClassification.from_pretrained(ROBERTA_ID, dtype=dt).to(dev).eval()
    except TypeError:
        rm = AutoModelForSequenceClassification.from_pretrained(ROBERTA_ID, torch_dtype=dt).to(dev).eval()
    fidx = None
    for k, v in rm.config.id2label.items():
        if str(v).lower() in ("fake", "ai", "machine", "generated"):
            fidx = int(k)
    S["roberta_fidx"] = fidx
    S["roberta_labels"] = {str(k): v for k, v in rm.config.id2label.items()}

    @torch.no_grad()
    def roberta_scores(texts, idx):
        out = []
        for i in range(0, len(texts), BATCH):
            e = enc(rt, texts[i:i + BATCH])
            out += torch.softmax(rm(**e).logits.float(), -1)[:, idx].tolist()
        return np.array(out)
    S["roberta"] = roberta_scores
    return S


def chunked(fn, texts, label, step=200):
    t0 = time.time(); parts = []
    for i in range(0, len(texts), step):
        parts.append(fn(texts[i:i + step]))
        el = time.time() - t0; done = min(i + step, len(texts))
        log("  %s %d/%d | elapsed %s | left ~%s" % (label, done, len(texts), fmt(el), fmt(el / done * (len(texts) - done))))
    if isinstance(parts[0], tuple):
        return tuple(np.concatenate([p[k] for p in parts]) for k in range(len(parts[0])))
    return np.concatenate(parts)


def main():
    check_files(CLEAN_CSV)
    log("Device: %s | tier %s | models %s + %s" % (DEVICE, TIER, BASE_ID, INST_ID))
    clean = load_clean(); tr, te = split(clean)
    det, tau = get_detector(tr, te)

    sets = {"RAID_test": balanced(te, N["RAID_test"])}
    if os.path.exists(MAGE_CSV):
        sets["MAGE"] = balanced(rp.load_mage(MAGE_CSV), N["MAGE"])
    if os.path.exists(HC3_JSONL):
        sets["HC3"] = balanced(rp.load_hc3(HC3_JSONL), N["HC3"])
    tw_dir = find_tweepfake(); det_tw = None
    if tw_dir:
        log("TweepFake found:", tw_dir)
        twte = load_tweepfake(tw_dir, "test")
        sets["TweepFake"] = balanced(twte, N["TweepFake"])
        log("Training SIEVE detector on TweepFake train (a few minutes)...")
        twtr = load_tweepfake(tw_dir, "train")
        det_tw = rp.Det().fit(twtr.text, twtr.ai)
    else:
        log("TweepFake NOT found. Skipping it. (Put train.csv, validation.csv, test.csv in "
            "'Literature Papers and Datasets\\TweepFake' to include it.)")
    if DRYRUN:
        sets = {k: v.head(40) for k, v in sets.items()}
    for k, v in sets.items():
        log("set %-10s n=%d (human %d, AI %d)" % (k, len(v), (v.ai == 0).sum(), (v.ai == 1).sum()))

    S = None if DRYRUN else make_scorers()
    flipped = False
    res = dict(device=DEVICE, gpu=GPU.get("name"), tier=TIER, base_model=BASE_ID, instruct_model=INST_ID,
               max_tokens=MAX_TOK, note="balanced samples; AUC and TPR@5%FPR; higher score = more machine-like")
    if S is not None:
        res["roberta_labels"] = S["roberta_labels"]
        fidx = S["roberta_fidx"] if S["roberta_fidx"] is not None else 0
        pilot = balanced(tr, 200, seed=1)
        pa = roc_auc_score(pilot.ai, S["roberta"](pilot.text.tolist(), fidx))
        log("RoBERTa pilot AUC on training sample: %.3f" % pa)
        if pa < 0.5:
            flipped = True; log("RoBERTa labels look inverted, flipping.")
        res["roberta_flipped"] = flipped
        # quick speed/sanity test of the Qwen scorers
        t0 = time.time(); f, b = S["qwen"](pilot.text.tolist()[:16])
        log("Qwen smoke test OK (16 texts in %.1fs). Example scores: %s %s" % (time.time() - t0, f[:3].round(2), b[:3].round(2)))

    rows = {}
    for name, df in sets.items():
        texts = df.text.tolist(); y = df.ai.values
        log("=== %s ===" % name)
        m = {}
        m["SIEVE_fused_RAIDtrained"] = det.fused(texts)[0]
        if name == "TweepFake" and det_tw is not None:
            m["SIEVE_fused_TweepFaketrained"] = det_tw.fused(texts)[0]
        if DRYRUN:
            rng = np.random.RandomState(0)
            for k in ("RoBERTa_OpenAI", "GPT2_loglik", "GPT2_logrank", "Binoculars_style_Qwen", "FastDetectGPT_Qwen"):
                m[k] = rng.rand(len(y))
        else:
            fdg, bino = chunked(S["qwen"], texts, "Qwen pair")
            m["Binoculars_style_Qwen"] = bino; m["FastDetectGPT_Qwen"] = fdg
            ll, lr = chunked(S["gpt2"], texts, "GPT-2")
            m["GPT2_loglik"] = ll; m["GPT2_logrank"] = lr
            fidx = S["roberta_fidx"] if S["roberta_fidx"] is not None else 0
            rb = chunked(lambda t: S["roberta"](t, fidx), texts, "RoBERTa")
            m["RoBERTa_OpenAI"] = (1 - rb) if flipped else rb
        res[name] = {}
        raw = pd.DataFrame({"y": y})
        for k, s in m.items():
            res[name][k] = rank_metrics(y, s); raw[k] = s
            log("  %-30s AUC %.3f | TPR@5%%FPR %.3f" % (k, res[name][k]["auc"], res[name][k]["tpr_at_5fpr"]))
        if name == "TweepFake" and "class_type" in twte.columns:
            pass
        raw.to_csv(os.path.join(RESULTS_DIR, "exp4_scores_%s.csv.gz" % name), index=False, compression="gzip")
        save_json("exp4_results.json", res)

    L = ["device %s (%s) | models %s + %s | balanced samples, same texts for all methods" % (DEVICE, GPU.get("name"), BASE_ID, INST_ID),
         "%-11s %-30s %7s %9s" % ("dataset", "method", "AUC", "TPR@5FPR")]
    for name in sets:
        for k, v in res[name].items():
            L.append("%-11s %-30s %7.3f %9.3f" % (name, k, v["auc"], v["tpr_at_5fpr"]))
    add_summary("EXP4 SUMMARY (copy this block into the chat)", L)
    # include exp4 json in the zip
    names = ["exp1_results.json", "exp2_results.json", "exp3_results.json", "exp4_results.json", "SIEVE_EXP_SUMMARY.txt", "exp_log.txt"]
    import zipfile
    zp = os.path.join(RESULTS_DIR, "SIEVE_RESULTS_TO_SEND.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            p = os.path.join(RESULTS_DIR, n)
            if os.path.exists(p):
                z.write(p, n)
    log("Packed results. SEND THIS FILE:", zp)
    log("EXP4 done in", fmt(time.time() - T0))


if __name__ == "__main__":
    main()
