# -*- coding: utf-8 -*-
"""
RAID pipeline for the AI-content-filter paper.
 1. Streams the huge RAID train.csv in chunks (never loads 11 GB into RAM).
 2. Cleans + draws a balanced stratified sample (clean) and an adversarial sample.
 3. Runs the same baselines used on MAGE/HC3 and writes small result files to send back.
All numbers come from real runs on YOUR data.  Nothing is invented.
"""
import argparse, json, os, re, string, sys, time, zlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

FEAT_CHARS = 2500          # every feature extractor sees at most the first 2500 characters
W_WORD, W_CHAR, W_STY = 0.5, 0.2, 0.3   # fusion weights (tuned earlier on MAGE inner-validation)
OUT = None; LOGF = None
T_START = time.time()
def fmt(sec):
    sec = int(sec); h, r = divmod(sec, 3600); m, s_ = divmod(r, 60)
    return (f'{h}h {m:02d}m' if h else f'{m}m {s_:02d}s')
TOTAL_STAGES = 8
def stage(n, name):
    log('')
    log(f'##### STAGE {n}/{TOTAL_STAGES}: {name}   | total time so far {fmt(time.time() - T_START)} #####')

def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    if LOGF:
        LOGF.write(s + '\n'); LOGF.flush()

# ----------------------------------------------------------------- features
STOP = set("the a an and or but of to in on at for with from by is are was were be been it this that these those as not no i you he she we they my your his her our their there here have has had do does did so if then than very can will just".split())
PUN = string.punctuation
def stylo(texts):
    rows = []
    for t in texts:
        t = t[:FEAT_CHARS]
        w = t.split(); n = max(len(w), 1); c = max(len(t), 1)
        sents = [s for s in re.split(r'[.!?]+\s', t) if s.strip()]
        sl = [len(s.split()) for s in sents] or [n]
        lw = [x.lower().strip(PUN) for x in w]
        b = t.encode('utf8', 'ignore')
        rows.append([
            np.log1p(n), np.log1p(c), (sum(len(x) for x in w) / n) if w else 0,
            len(set(lw)) / n, np.mean(sl), np.std(sl), len(sents) / n,
            sum(map(t.count, PUN)) / c, t.count(',') / n, t.count('.') / n,
            t.count('?') / n, t.count('!') / n, t.count('"') / n, t.count("'") / n, t.count('(') / n, t.count(':') / n,
            len(re.findall(r'\d', t)) / c, len(re.findall(r'[A-Z]', t)) / c,
            sum(x in STOP for x in lw) / n, t.count('\n') / n,
            len(zlib.compress(b)) / max(len(b), 1),
            (len(t) - len(t.encode('ascii', 'ignore'))) / c, (t.count(' ,') + t.count(' .')) / n])
    return np.array(rows, dtype=float)

def metrics(y, p, thr=0.5):
    y = np.asarray(y); p = np.asarray(p)
    d = dict(n=int(len(y)), acc=float(accuracy_score(y, p >= thr)))
    if len(set(y)) == 2:
        fpr, tpr, _ = roc_curve(y, p)
        d.update(f1=float(f1_score(y, p >= thr)), auc=float(roc_auc_score(y, p)),
                 tpr_at_5fpr=float(np.interp(0.05, fpr, tpr)))
    return d

class Det:
    """word TF-IDF LR + char TF-IDF LR + stylometric GBM, fused with fixed weights."""
    def fit(self, texts, y):
        texts = [t[:FEAT_CHARS] for t in texts]
        t0 = time.time()
        self.vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300000, sublinear_tf=True, dtype=np.float32)
        self.cw = LogisticRegression(C=10, solver='liblinear').fit(self.vw.fit_transform(texts), y); log('  word fit', round(time.time() - t0))
        self.vc = TfidfVectorizer(analyzer='char', ngram_range=(3, 4), min_df=5, max_features=100000, sublinear_tf=True, lowercase=False, dtype=np.float32)
        self.cc = LogisticRegression(C=10, solver='liblinear').fit(self.vc.fit_transform([t[:600] for t in texts]), y); log('  char fit', round(time.time() - t0))
        self.cs = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0).fit(stylo(texts), y); log('  stylo fit', round(time.time() - t0))
        return self
    def parts(self, texts):
        texts = [t[:FEAT_CHARS] for t in texts]
        return dict(word=self.cw.predict_proba(self.vw.transform(texts))[:, 1],
                    char=self.cc.predict_proba(self.vc.transform([t[:600] for t in texts]))[:, 1],
                    stylo=self.cs.predict_proba(stylo(texts))[:, 1])
    def fused(self, texts):
        p = self.parts(texts); return W_WORD * p['word'] + W_CHAR * p['char'] + W_STY * p['stylo'], p

def save(res):
    json.dump(res, open(OUT / 'raid_results.json', 'w'), indent=1)

# ----------------------------------------------------------------- streaming sample
def find_cols(cols):
    low = {c.lower(): c for c in cols}
    g = lambda *names: next((low[n] for n in names if n in low), None)
    m = dict(text=g('generation', 'text'), model=g('model'), domain=g('domain'), attack=g('attack'),
             decoding=g('decoding'), rep=g('repetition_penalty'), source=g('source_id'), id=g('id'))
    return m

def trim(df):
    df = df.sort_values('_k')
    df['_r'] = df.groupby('_cell', sort=False).cumcount()
    return df[df['_r'] < df['_cap']].drop(columns='_r')

def stream_sample(path, args):
    hdr = pd.read_csv(path, nrows=0, encoding='utf-8', encoding_errors='replace').columns.tolist()
    log('COLUMNS:', hdr)
    (OUT / 'columns.txt').write_text('\n'.join(hdr))
    cm = find_cols(hdr)
    if not cm['text'] or not cm['model']:
        raise SystemExit('Cannot find text/model columns. Columns are: %s' % hdr)
    use = [v for v in cm.values() if v]
    rng = np.random.RandomState(42)
    clean = adv = None
    stats = dict(rows=0, human=0, chars=0, model={}, domain={}, attack={}, decoding={})
    def add(d, vc):
        for k, v in vc.items(): d[str(k)] = d.get(str(k), 0) + int(v)
    t0 = time.time()
    total_bytes = os.path.getsize(path)
    fh = open(path, 'rb')
    rd = pd.read_csv(fh, usecols=use, chunksize=args.chunksize, dtype=str, keep_default_na=False, na_values=[''], encoding='utf-8', encoding_errors='replace')
    for i, ch in enumerate(rd):
        if args.max_chunks and i >= args.max_chunks: break
        txt = ch[cm['text']].fillna('').str.replace('\x00', '', regex=False).str.strip()
        ch[cm['text']] = txt
        ch = ch[txt.str.len() > 20].copy()
        mod = ch[cm['model']].fillna('NA').str.lower()
        ch['_h'] = (mod == 'human')
        att = ch[cm['attack']].fillna('none').str.lower() if cm['attack'] else pd.Series('none', index=ch.index)
        isadv = ~att.isin(['none', ''])
        dom = ch[cm['domain']].fillna('NA') if cm['domain'] else pd.Series('NA', index=ch.index)
        stats['rows'] += len(ch); stats['human'] += int(ch['_h'].sum()); stats['chars'] += int(txt.loc[ch.index].str.len().sum())
        add(stats['model'], mod.value_counts()); add(stats['domain'], dom.value_counts())
        add(stats['attack'], att.value_counts())
        if cm['decoding']: add(stats['decoding'], ch[cm['decoding']].fillna('NA').value_counts())
        ch['_k'] = rng.rand(len(ch))
        # clean pool: no attack; cell = (human?, model, domain)
        c = ch[~isadv.values].copy()
        c['_cell'] = c['_h'].astype(str) + '|' + mod[c.index] + '|' + dom[c.index]
        c['_cap'] = np.where(c['_h'], args.k_human, args.k_ai)
        clean = trim(c) if clean is None else trim(pd.concat([clean, trim(c)], ignore_index=True))
        # adversarial pool: cell = attack
        a = ch[isadv.values].copy()
        if len(a):
            a['_cell'] = att[a.index]; a['_cap'] = args.k_adv
            adv = trim(a) if adv is None else trim(pd.concat([adv, trim(a)], ignore_index=True))
        if i % 3 == 0:
            pct = ((i + 1) / args.max_chunks) if args.max_chunks else min(fh.tell() / total_bytes, 0.999)
            el = time.time() - t0; eta = el / max(pct, 1e-6) * (1 - pct)
            log(f'  READING FILE: {pct*100:5.1f}% done | elapsed {fmt(el)} | time left for this stage ~ {fmt(eta)} | rows seen {stats["rows"]:,}')
    def finish(df):
        if df is None: return None
        df = df.rename(columns={cm['text']: 'text', cm['model']: 'model'})
        if cm['domain']: df = df.rename(columns={cm['domain']: 'domain'})
        else: df['domain'] = 'NA'
        if cm['attack']: df = df.rename(columns={cm['attack']: 'attack'})
        else: df['attack'] = 'none'
        df['ai'] = (~df['_h']).astype(int)
        df['text'] = df['text'].str.slice(0, 6000)
        df['group'] = df[cm['source']] if cm['source'] else (df[cm['id']] if cm['id'] else np.arange(len(df)).astype(str))
        if cm['decoding']: df = df.rename(columns={cm['decoding']: 'decoding'})
        else: df['decoding'] = 'NA'
        keep = ['text', 'ai', 'model', 'domain', 'attack', 'decoding', 'group']
        df = df[keep].drop_duplicates('text').reset_index(drop=True)
        return df
    fh.close(); log('  READING FILE: 100% done')
    clean, adv = finish(clean), finish(adv)
    stats['seconds'] = round(time.time() - t0)
    return clean, adv, stats

# ----------------------------------------------------------------- other datasets
def load_mage(p):
    m = pd.read_csv(p, encoding='utf-8', encoding_errors='replace'); m['ai'] = (m.label == 0).astype(int); m = m.drop_duplicates('text'); return m[['text', 'ai']]
def load_hc3(p):
    import json as js; rows = []
    for l in open(p, encoding='utf8', errors='replace'):
        d = js.loads(l)
        rows += [(a, 0) for a in d['human_answers']] + [(a, 1) for a in d['chatgpt_answers']]
    h = pd.DataFrame(rows, columns=['text', 'ai']); h = h[h.text.str.strip().str.len() > 0].drop_duplicates('text')
    a = h[h.ai == 1]; b = h[h.ai == 0].sample(len(a), random_state=42)
    return pd.concat([a, b]).sample(frac=1, random_state=42).reset_index(drop=True)
def load_hing(p):
    sents, cur = [], []
    for line in open(p, encoding='utf8', errors='replace'):
        line = line.rstrip('\n')
        if not line.strip():
            if cur: sents.append(' '.join(cur)); cur = []
        else:
            q = line.split('\t')
            if len(q) == 2: cur.append(q[0])
    if cur: sents.append(' '.join(cur))
    g = pd.DataFrame({'text': sents}); g = g[g.text.str.split().str.len() >= 6].drop_duplicates('text')
    return g.sample(min(5000, len(g)), random_state=0).reset_index(drop=True)

# ----------------------------------------------------------------- main
def main():
    global OUT, LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument('--raid', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--mage', default=''); ap.add_argument('--hc3', default=''); ap.add_argument('--hing', default='')
    ap.add_argument('--chunksize', type=int, default=40000)
    ap.add_argument('--k-ai', type=int, default=400); ap.add_argument('--k-human', type=int, default=4400); ap.add_argument('--k-adv', type=int, default=2000)
    ap.add_argument('--resample', action='store_true'); ap.add_argument('--max-chunks', type=int, default=0)
    a = ap.parse_args()
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); LOGF = open(OUT / 'run_log.txt', 'a', encoding='utf8')
    log('=== RAID pipeline start ===', a)
    cp, ap_ = OUT / 'clean_sample.csv.gz', OUT / 'adv_sample.csv.gz'
    res = {}
    stage(1, 'read the big RAID file and draw samples (longest stage, has a progress bar)')
    if cp.exists() and not a.resample:
        log('Reusing existing samples (use --resample to redo)'); clean = pd.read_csv(cp, keep_default_na=False, na_values=[]); adv = pd.read_csv(ap_, keep_default_na=False, na_values=[]) if ap_.exists() else None
        res['stats'] = json.load(open(OUT / 'raid_stats.json')) if (OUT / 'raid_stats.json').exists() else {}
    else:
        clean, adv, stats = stream_sample(a.raid, a)
        clean.to_csv(cp, index=False, compression='gzip')
        if adv is not None: adv.to_csv(ap_, index=False, compression='gzip')
        json.dump(stats, open(OUT / 'raid_stats.json', 'w'), indent=1); res['stats'] = stats
        log('Stats:', json.dumps({k: v for k, v in stats.items() if k in ('rows', 'human', 'seconds')}))
    clean['ai'] = clean['ai'].astype(int); clean['group'] = clean['group'].astype(str)
    if adv is not None: adv['ai'] = adv['ai'].astype(int)
    log('clean sample', len(clean), 'AI share', round(clean.ai.mean(), 3), '| adv sample', 0 if adv is None else len(adv))
    clean.head(30).assign(text=lambda d: d.text.str.slice(0, 300)).to_csv(OUT / 'sample_preview.csv', index=False)
    res['sample'] = dict(clean_n=len(clean), clean_ai_share=float(clean.ai.mean()), adv_n=0 if adv is None else len(adv),
                         clean_models=clean.model.value_counts().to_dict(), clean_domains=clean.domain.value_counts().to_dict(),
                         median_words=float(clean.text.str.split().str.len().median()))
    save(res)

    # ---- E1 within-RAID, group split by source document
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tri, tei = next(gss.split(clean, groups=clean['group']))
    tr, te = clean.iloc[tri].reset_index(drop=True), clean.iloc[tei].reset_index(drop=True)
    stage(2, 'train the detector on RAID sample (3 models, a few minutes each)')
    log('E1 train', len(tr), 'test', len(te)); det = Det().fit(tr.text, tr.ai)
    stage(3, 'test on held-out RAID texts')
    pf, parts = det.fused(te.text)
    res['E1_within_raid'] = {k: metrics(te.ai, v) for k, v in dict(word=parts['word'], char=parts['char'], stylo=parts['stylo'], fused=pf).items()}
    hum = te.ai.values == 0; tau = float(np.quantile(pf[hum], 0.95)); res['tau_5fpr_raid'] = tau
    def brk(col):
        out = {}
        for k, g in te.groupby(col):
            ix = g.index.values; out[str(k)] = dict(n=len(ix), acc=float(((pf[ix] >= .5) == g.ai.values).mean()),
                    recall_at_tau=float((pf[ix][g.ai.values == 1] >= tau).mean()) if (g.ai.values == 1).any() else None)
        return out
    res['E1_by_model'] = brk('model'); res['E1_by_domain'] = brk('domain'); res['E1_by_decoding'] = brk('decoding')
    save(res); log('E1 fused', res['E1_within_raid']['fused'])

    # ---- E2 short-text curve
    stage(4, 'short-text test (10..160 words)')
    tl = te[te.text.str.split().str.len() >= 160]
    if len(tl) > 6000: tl = tl.sample(6000, random_state=0)
    res['E2_truncation'] = []
    for n in [10, 20, 40, 80, 160]:
        p, _ = det.fused([' '.join(t.split()[:n]) for t in tl.text]); r = metrics(tl.ai, p); r['words'] = n; res['E2_truncation'].append(r); log('E2', n, r)
    save(res)

    # ---- E3 adversarial attacks
    stage(5, 'adversarial attack test')
    if adv is not None and len(adv):
        p, _ = det.fused(adv.text); adv['p'] = p; res['E3_attacks'] = {}
        clean_recall = float((pf[te.ai.values == 1] >= tau).mean())
        for k, g in adv.groupby('attack'):
            ai = g[g.ai == 1]
            res['E3_attacks'][str(k)] = dict(n=len(g), n_ai=len(ai), n_human=int((g.ai == 0).sum()),
                ai_recall_at_tau=float((ai.p >= tau).mean()) if len(ai) else None,
                ai_recall_at_0_5=float((ai.p >= .5).mean()) if len(ai) else None,
                human_fpr_at_tau=float((g[g.ai == 0].p >= tau).mean()) if (g.ai == 0).any() else None)
        res['E3_clean_ai_recall_at_tau'] = clean_recall; save(res); log('E3 done')

    # ---- E4 cross-dataset
    stage(6, 'RAID model tested on MAGE and HC3')
    mage = load_mage(a.mage) if a.mage and Path(a.mage).exists() else None
    hc3 = load_hc3(a.hc3) if a.hc3 and Path(a.hc3).exists() else None
    res['E4_cross'] = {}
    if mage is not None:
        p, _ = det.fused(mage.text); res['E4_cross']['RAID_to_MAGE'] = metrics(mage.ai, p); log('RAID->MAGE', res['E4_cross']['RAID_to_MAGE'])
    if hc3 is not None:
        p, _ = det.fused(hc3.text); res['E4_cross']['RAID_to_HC3'] = metrics(hc3.ai, p); log('RAID->HC3', res['E4_cross']['RAID_to_HC3'])
    save(res)
    if mage is not None:
        stage(7, 'train on MAGE, test on RAID (MAGE->RAID)')
        log('Training on MAGE for MAGE->RAID'); dm = Det().fit(mage.text, mage.ai)
        p, _ = dm.fused(te.text); res['E4_cross']['MAGE_to_RAID'] = metrics(te.ai, p); log('MAGE->RAID', res['E4_cross']['MAGE_to_RAID'])
        if hc3 is not None:
            p, _ = dm.fused(hc3.text); res['E4_cross']['MAGE_to_HC3'] = metrics(hc3.ai, p)
    save(res)

    # ---- E5 Hinglish false positives (RAID-trained detector)
    stage(8, 'Hinglish false-positive test, then packaging')
    if a.hing and Path(a.hing).exists():
        g = load_hing(a.hing); p, _ = det.fused(g.text)
        res['E5_hinglish'] = dict(n=len(g), tau=tau, fpr_at_tau=float((p >= tau).mean()), fpr_at_0_5=float((p >= .5).mean()), mean_score=float(p.mean()))
        log('E5', res['E5_hinglish']); save(res)

    # ---- package
    zp = OUT / 'RAID_RESULTS_TO_SEND.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ['raid_results.json', 'raid_stats.json', 'columns.txt', 'sample_preview.csv', 'run_log.txt']:
            if (OUT / f).exists(): z.write(OUT / f, f)
    log(f'ALL DONE in {fmt(time.time() - T_START)}. Send this file: {zp}')

if __name__ == '__main__':
    main()
