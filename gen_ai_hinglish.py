"""
gen_ai_hinglish.py  -  make ~400 AI-written Hinglish / Marathi-English social posts
for the SIEVE recall test. Uses only the Python standard library (no pip install).

Run in IDLE (Python 3.10): open file, press F5, paste your Gemini API key when asked.
Output: ai_hinglish.csv in the Research Paper folder (or the current folder).
Safe to stop and re-run: finished (language, topic) pairs are skipped.

Key: free at https://aistudio.google.com  ->  "Get API key".
Never paste the key into the paper, the chat or GitHub.
"""
import csv, json, os, re, sys, time, urllib.request, urllib.error

BASE = "https://generativelanguage.googleapis.com/v1beta"
MODEL = ""            # leave empty = auto-pick a Flash model; or type e.g. "gemini-2.5-flash"
POSTS_PER_CALL = 10
SLEEP = 7             # seconds between calls (free tier rate limit)

FOLDER = r"C:\Users\Yusuf\Downloads\Research Paper"
if not os.path.isdir(FOLDER):
    FOLDER = os.getcwd()
OUT = os.path.join(FOLDER, "ai_hinglish.csv")

TOPICS = [
    "cricket match", "bollywood movie", "college exams", "mumbai local train",
    "street food", "monsoon rain", "traffic jam", "job interview",
    "online shopping sale", "diwali celebration", "gym and fitness", "mobile phone review",
    "friendship", "weekend plans", "politics and elections", "inflation and prices",
    "startup and business", "relationship advice", "festival wishes", "daily motivation",
]
LANGS = {
    "hinglish": "Hinglish (Hindi written in Roman/English letters, mixed with English words)",
    "marathi_english": "Marathi written in Roman/English letters, mixed with English words",
}


def call(url, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))


def pick_models(key):
    """Return candidate models, stable Flash models first. Preview/omni models often have zero free quota."""
    if MODEL:
        return [MODEL]
    d = call("%s/models?key=%s&pageSize=200" % (BASE, key))
    stable, other = [], []
    for m in d.get("models", []):
        n = m["name"].replace("models/", "")
        if "generateContent" not in m.get("supportedGenerationMethods", []):
            continue
        if any(x in n for x in ("image", "tts", "live", "audio", "embed", "exp", "thinking", "robotics", "omni", "vision")):
            continue
        if "flash" in n:
            (other if "preview" in n else stable).append(n)
    stable.sort(reverse=True); other.sort(reverse=True)
    names = stable + other
    if not names:
        sys.exit("No Flash model found. Set MODEL at the top of the script.")
    return names


def normalise(t):
    """Match the human Hinglish corpus format: lowercase, no punctuation."""
    t = re.sub(r"[^\w\s]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


def parse_list(txt):
    txt = txt.strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
    arr = json.loads(txt)
    return [str(x).strip() for x in arr if isinstance(x, (str, int, float)) and str(x).strip()]


def main():
    key = input("Paste Gemini API key: ").strip()
    models = pick_models(key)
    print("Candidate models (tried in this order):", models[:6])
    mi = 0

    done, seen = set(), set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["lang"], r["topic"]))
                seen.add(r["text"])
    new_file = not os.path.exists(OUT)
    f = open(OUT, "a", encoding="utf-8-sig", newline="")
    w = csv.writer(f)
    if new_file:
        w.writerow(["text", "text_normalised", "lang", "topic", "model", "date"])

    total = len(done) and sum(1 for _ in open(OUT, encoding="utf-8-sig")) - 1
    for lang, desc in LANGS.items():
        for topic in TOPICS:
            if (lang, topic) in done:
                continue
            prompt = (
                "Write %d different short social media posts (tweet or Instagram comment style, "
                "1 to 3 sentences each) about: %s. Language: %s. "
                "Sound like a normal Indian user posting casually. "
                "Return ONLY a JSON array of %d strings, nothing else."
                % (POSTS_PER_CALL, topic, desc, POSTS_PER_CALL)
            )
            payload = {"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 1.0, "responseMimeType": "application/json"}}
            posts = None
            for attempt in range(10):
                model = models[mi % len(models)]
                url = "%s/models/%s:generateContent?key=%s" % (BASE, model, key)
                try:
                    d = call(url, payload)
                    posts = parse_list(d["candidates"][0]["content"]["parts"][0]["text"])
                    break
                except urllib.error.HTTPError as e:
                    print("  %s -> HTTP %s" % (model, e.code))
                    if e.code in (400, 401, 403) and len(models) == 1:
                        sys.exit("Key/model problem (HTTP %s). Check key and MODEL." % e.code)
                    mi += 1                       # quota or model problem: switch model
                    if attempt >= len(models) - 1:
                        time.sleep(30)            # every model failed once: wait, then retry
                except Exception as e:
                    print("  error:", repr(e)[:150])
                    time.sleep(10)
            if not posts:
                print("  skipped", lang, topic)
                continue
            n = 0
            for p in posts:
                if p in seen:
                    continue
                seen.add(p)
                w.writerow([p, normalise(p), lang, topic, models[mi % len(models)], time.strftime("%Y-%m-%d")])
                n += 1
            f.flush()
            total += n
            print("%-16s %-24s +%d  (total %d)" % (lang, topic, n, total))
            time.sleep(SLEEP)
    f.close()
    print("\nDONE. File:", OUT)
    print("Rows:", total, "| Last model:", models[mi % len(models)])


main()
