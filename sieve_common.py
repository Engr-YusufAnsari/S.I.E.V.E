# -*- coding: utf-8 -*-
"""
Shared helpers for the SIEVE experiment scripts (exp1, exp2, exp3).
You normally do NOT need to edit this file. It searches your Research Paper folder, Downloads, Desktop and
Documents for the data files and prints what it found. If something says NOT FOUND, fill in the MANUAL line.
raid_pipeline.py must sit in the SAME folder as these scripts.
"""
import os, sys, json, math, time, pickle, zipfile
import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
DL = os.environ.get("SIEVE_DL", os.path.join(HOME, "Downloads"))
CODE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- ONLY if auto-detect fails: type the full path of that file between the quotes, like r"C:\folder\file.csv" ----
MANUAL = dict(CLEAN_CSV=r"", HING_TXT=r"", MAGE_CSV=r"", HC3_JSONL=r"", RAID_TRAIN_CSV=r"", TWEEPFAKE_DIR=r"")


def _walk_find(filename, roots, must_contain="", min_size=0, maxdepth=6):
    seen = set()
    for r in roots:
        r = os.path.abspath(r)
        if r in seen or not os.path.isdir(r):
            continue
        seen.add(r)
        base = r.rstrip(os.sep).count(os.sep)
        for dp, dn, fn in os.walk(r):
            if dp.count(os.sep) - base >= maxdepth:
                dn[:] = []
            if filename in fn:
                p = os.path.join(dp, filename)
                try:
                    if must_contain.lower() in p.lower() and os.path.getsize(p) >= min_size:
                        return p
                except OSError:
                    pass
    return None


def _find(key, filename, must_contain="", min_size=0):
    if MANUAL.get(key):
        return MANUAL[key]
    roots = [CODE_DIR, os.path.dirname(CODE_DIR), DL, os.path.join(HOME, "Desktop"),
             os.path.join(HOME, "Documents"), os.path.join(HOME, "OneDrive")]
    return _walk_find(filename, roots, must_contain, min_size)


CLEAN_CSV = _find("CLEAN_CSV", "clean_sample.csv.gz") or os.path.join(DL, "raid_results", "clean_sample.csv.gz")
RESULTS_DIR = os.path.dirname(CLEAN_CSV)
HING_TXT = _find("HING_TXT", "all.txt", must_contain="HingLID") or "NOT FOUND: L3Cube-HingLID all.txt"
MAGE_CSV = _find("MAGE_CSV", "MAGE Machine-generated Text Detection in the Wild train.csv") or "NOT FOUND: MAGE train.csv"
HC3_JSONL = _find("HC3_JSONL", "HC3 Human ChatGPT Comparison Corpus all.jsonl") or "NOT FOUND: HC3 all.jsonl"
RAID_TRAIN_CSV = _find("RAID_TRAIN_CSV", "train.csv", min_size=1_000_000_000) or os.path.join(DL, "train.csv")
print("Auto-detected paths:")
for _k, _v in [("clean_sample", CLEAN_CSV), ("Hinglish all.txt", HING_TXT), ("MAGE csv", MAGE_CSV),
               ("HC3 jsonl", HC3_JSONL), ("RAID train.csv", RAID_TRAIN_CSV)]:
    print("  %-16s %s" % (_k, _v))

os.makedirs(RESULTS_DIR, exist_ok=True)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
try:
    import raid_pipeline as rp
except ImportError:
    raise SystemExit("raid_pipeline.py not found. Put it in the same folder as this script: " + CODE_DIR)

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, roc_curve

T0 = time.time()


def fmt(sec):
    sec = int(sec); h, r = divmod(sec, 3600); m, s = divmod(r, 60)
    return ("%dh %02dm" % (h, m)) if h else ("%dm %02ds" % (m, s))


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        with open(os.path.join(RESULTS_DIR, "exp_log.txt"), "a", encoding="utf8") as f:
            f.write(s + "\n")
    except Exception:
        pass


def check_files(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise SystemExit("These files were not found:\n  " + "\n  ".join(missing) +
                         "\nFix the path (edit DL near the top of sieve_common.py) and run again.")


def load_clean():
    check_files(CLEAN_CSV)
    df = pd.read_csv(CLEAN_CSV, keep_default_na=False, na_values=[])
    df["ai"] = df["ai"].astype(int)
    df["group"] = df["group"].astype(str)
    df["text"] = df["text"].astype(str)
    return df


def split(df):
    """Same 80/20 source-grouped split as raid_pipeline.py (random_state=42)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tri, tei = next(gss.split(df, groups=df["group"]))
    return df.iloc[tri].reset_index(drop=True), df.iloc[tei].reset_index(drop=True)


def get_detector(tr, te):
    """Train the RAID detector once (same code as raid_pipeline.py), cache it, reuse it in later scripts."""
    pk = os.path.join(RESULTS_DIR, "det_raid.pkl")
    if os.path.exists(pk):
        try:
            with open(pk, "rb") as f:
                d = pickle.load(f)
            log("Loaded cached RAID detector:", pk, "| tau =", round(d["tau"], 4))
            return d["det"], d["tau"]
        except Exception as e:
            log("Cache could not be loaded (%s). Retraining." % e)
    log("Training the RAID detector. This takes several minutes, and only happens once.")
    det = rp.Det().fit(tr.text, tr.ai)
    pf, _ = det.fused(te.text)
    tau = float(np.quantile(pf[te.ai.values == 0], 0.95))
    with open(pk, "wb") as f:
        pickle.dump({"det": det, "tau": tau}, f, protocol=pickle.HIGHEST_PROTOCOL)
    log("Detector trained and cached. tau =", round(tau, 4), "(your first full run gave 0.5716)")
    return det, tau


def rank_metrics(y, s):
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    fpr, tpr, _ = roc_curve(y, s)
    return dict(n=int(len(y)), auc=float(roc_auc_score(y, s)), tpr_at_5fpr=float(np.interp(0.05, fpr, tpr)))


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - a) / d, 4), round((c + a) / d, 4)]


def save_json(name, obj):
    p = os.path.join(RESULTS_DIR, name)
    with open(p, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1)
    return p


def add_summary(title, lines):
    block = "\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70 + "\n" + "\n".join(lines) + "\n"
    print(block, flush=True)
    with open(os.path.join(RESULTS_DIR, "SIEVE_EXP_SUMMARY.txt"), "a", encoding="utf8") as f:
        f.write(block)


def pack():
    zp = os.path.join(RESULTS_DIR, "SIEVE_RESULTS_TO_SEND.zip")
    names = ["exp1_results.json", "exp2_results.json", "exp3_results.json", "SIEVE_EXP_SUMMARY.txt", "exp_log.txt"]
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            p = os.path.join(RESULTS_DIR, n)
            if os.path.exists(p):
                z.write(p, n)
    log("Packed results. SEND THIS FILE:", zp)
    return zp


# ---------------------------------------------------------------- TweepFake (optional)
def find_tweepfake():
    """Folder that holds TweepFake's train.csv, validation.csv and test.csv (downloaded from Kaggle)."""
    if MANUAL.get("TWEEPFAKE_DIR"):
        return MANUAL["TWEEPFAKE_DIR"]
    roots = [CODE_DIR, os.path.dirname(CODE_DIR), DL, os.path.join(HOME, "Desktop"),
             os.path.join(HOME, "Documents"), os.path.join(HOME, "OneDrive")]
    seen = set()
    for r in roots:
        r = os.path.abspath(r)
        if r in seen or not os.path.isdir(r):
            continue
        seen.add(r)
        base = r.rstrip(os.sep).count(os.sep)
        for dp, dn, fn in os.walk(r):
            if dp.count(os.sep) - base >= 6:
                dn[:] = []
            if "test.csv" in fn and "train.csv" in fn:
                try:
                    with open(os.path.join(dp, "test.csv"), "r", encoding="utf-8", errors="replace") as f:
                        head = f.readline().lower()
                    if "account" in head or "class_type" in head or "screen_name" in head:
                        return dp
                except OSError:
                    pass
    return None


def load_tweepfake(folder, split="test"):
    """Robust TweepFake reader. The Kaggle CSVs contain tweets with unbalanced quotes and ';' inside the text,
    which makes pandas fail. This reads the file line by line: screen_name;text;account.type;class_type."""
    names = {"train": ["train.csv"], "validation": ["validation.csv", "valid.csv"], "test": ["test.csv"]}[split]
    path = None
    for n in names:
        if os.path.exists(os.path.join(folder, n)):
            path = os.path.join(folder, n); break
    if path is None:
        raise SystemExit("TweepFake %s file not found in %s" % (split, folder))
    raw = open(path, "rb").read()
    txt = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            txt = raw.decode(enc); break
        except UnicodeDecodeError:
            continue
    lines = txt.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    head = lines[0].strip().strip("\ufeff")
    sep = ";" if head.count(";") >= head.count(",") else ","
    cols = [c.strip().strip('"').strip("'").lower() for c in head.split(sep)]
    if "text" not in cols:
        raise SystemExit("TweepFake: no 'text' column in %s\nFirst 300 chars: %r" % (path, txt[:300]))
    ti = cols.index("text"); n = len(cols); tail = n - ti - 1
    lab = None
    for c in ("account.type", "account_type", "class_type", "label", "type"):
        if c in cols:
            lab = cols.index(c); break
    if lab is None or tail < 1:
        raise SystemExit("TweepFake: cannot find label column. Columns: %s" % cols)
    rows = []; cur = ""
    for ln in lines[1:]:
        if not ln.strip():
            continue
        cur = (cur + " " + ln.strip()) if cur else ln
        parts = cur.split(sep)
        if len(parts) < n:                       # tweet continues on the next physical line
            if len(cur) > 3000:
                cur = ""
            continue
        text = sep.join(parts[ti:len(parts) - tail]).strip().strip('"')
        post = parts[len(parts) - tail:]
        label = post[lab - ti - 1].strip().strip('"').lower()
        cls = post[-1].strip().strip('"').lower()
        rows.append([text, label, cls])
        cur = ""
    df = pd.DataFrame(rows, columns=["text", "label", "class_type"])
    df = df[df["label"].isin(["human", "bot"]) | df["class_type"].isin(["human", "gpt2", "rnn", "others"])]
    df["ai"] = (df["label"] != "human").astype(int)
    out = df[["text", "ai", "class_type"]]
    out = out[out.text.str.strip().str.len() > 5].reset_index(drop=True)
    if len(out) < 100 or out.ai.nunique() < 2:
        raise SystemExit("TweepFake parse gave %d rows. First 300 chars of %s: %r" % (len(out), path, txt[:300]))
    log("TweepFake %s: %d rows (%d AI, %d human)" % (split, len(out), int(out.ai.sum()), int((out.ai == 0).sum())))
    return out
