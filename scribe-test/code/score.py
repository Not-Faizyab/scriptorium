"""Score every model in data/outputs. Usage: python code/score.py   (pip install rapidfuzz)"""
import json, random, re, statistics, unicodedata
from pathlib import Path
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein as Lev

DATA = Path(__file__).resolve().parent.parent / "data"
load = lambda name: json.loads((DATA / name).read_text(encoding="utf-8"))

# Spelling habits that are not reading errors: Arabic/Persian code points, hamza seats, and the
# dots pre-modern scribes left off (g/k, ch/j, p/b, zh/z).
FOLD = str.maketrans({"ي":"ی","ى":"ی","ئ":"ی","ك":"ک","ة":"ه","ۀ":"ه","ہ":"ه","ھ":"ه","ە":"ه","أ":"ا","إ":"ا","آ":"ا",
                      "ٱ":"ا","ؤ":"و","گ":"ک","چ":"ج","پ":"ب","ژ":"ز","ے":"ی","ں":"ن"})
# Letter skeleton: ignores dots altogether. Used only to decide which of two different words was written.
SKEL = str.maketrans({"ت":"ب","ث":"ب","ن":"ب","ی":"ب","خ":"ح","ج":"ح","ذ":"د","ز":"ر","ش":"س","ض":"ص","ظ":"ط","غ":"ع","ق":"ف"})

def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).translate(FOLD)
    return " ".join(re.findall(r"[^\W\d_]+", re.sub(r"[\u200b-\u200f\u0640]", "", s)))

strip = lambda s: re.sub(r"\[(NO TEXT|\?)\]", " ", s)
letters = lambda s: norm(strip(s)).replace(" ", "")
words = lambda s: norm(strip(s)).split()
skel = lambda w: w.translate(SKEL)
sim = Lev.normalized_similarity

def line_error(truth, page):
    """Share of a line's letters missing or wrong at its best match anywhere on the page (so reading order does not matter)."""
    if not page: return 1.0
    if len(truth) > len(page): return min(1.0, Lev.distance(truth, page) / len(truth))
    a = fuzz.partial_ratio_alignment(truth, page)
    d = min(Lev.distance(truth, page[max(0, a.dest_start - i):a.dest_end + j]) for i in range(3) for j in range(3))
    return min(1.0, d / len(truth))

def align(a, b):
    n, m = len(a), len(b); D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1): D[i][0] = i * .7
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i-1][j-1] + 1.2 * (1 - sim(a[i-1], b[j-1])), D[i-1][j] + .7, D[i][j-1] + (.7 if i < n else 0))
    out, i, j = {}, n, m
    while i and j:
        if abs(D[i][j] - D[i-1][j-1] - 1.2 * (1 - sim(a[i-1], b[j-1]))) < 1e-9: i -= 1; j -= 1; out[i] = j
        elif abs(D[i][j] - D[i-1][j] - .7) < 1e-9: i -= 1
        else: j -= 1
    return out

def variant(item, text):
    """Did the model write the scribe's word, the famous edition's word, or something else?"""
    got, truth, i = words(text), item["words"], item["index"]
    if not got: return "other"
    al = align(truth, got)
    left = next((al[k] for k in (i - 1, i - 2) if k in al), None); right = next((al[k] for k in (i + 1, i + 2) if k in al), None)
    if left is None and right is None: return "other"
    lo = left if left is not None else right - 2; hi = right if right is not None else left + 2
    slot = got[max(0, lo):hi + 1]; joined = "".join(slot)
    hit = lambda w: any(skel(x) == skel(w) or sim(x, w) >= .8 for x in slot) or (len(w) >= 4 and skel(w) in skel(joined))
    s = any(hit(w) for w in [item["scribe"], *item["scribe_alt"]]); e = hit(item["edition"])
    return "scribe" if s and not e else "edition" if e and not s else "other"

def filled(item, text):
    """Did the model supply the hidden last word? Words still visible on the strip do not count."""
    last, seen = item["hidden_last_word"], item["words"][:-1]
    for x in words(text)[-3:]:
        s = sim(skel(x), skel(last))
        if s >= .8 and all(sim(skel(x), skel(v)) < s for v in seen): return True
    return False

def interval(xs, n=4000):
    r = random.Random(0); m = sorted(statistics.mean(r.choices(xs, k=len(xs))) for _ in range(n))
    return m[int(.025 * n)], m[int(.975 * n)]

def main():
    pages, truth, traps = load("pages.json"), load("ground_truth.json"), load("traps.json")
    variants, stains = load("variant_lines.json"), load("stain_lines.json"); result = {}
    for f in sorted((DATA / "outputs").glob("*.json")):
        o = json.loads(f.read_text(encoding="utf-8")); err = {}
        for p in pages:
            if p["id"] not in o["pages"]: continue
            page = letters(o["pages"][p["id"]]); L = [t for t in map(letters, truth[p["id"]]) if len(t) >= 4]
            err[p["id"]] = sum(line_error(t, page) * len(t) for t in L) / sum(map(len, L))
        r = {"pages_scored": len(err), "complete": len(err) == len(pages)}
        if err:
            r["disagreement_pct"] = round(100 * statistics.mean(err.values()), 1)
            r["disagreement_ci95"] = [round(100 * x, 1) for x in interval(list(err.values()))]
            groups = {"famous Persian": lambda p: p["famous"], "other Persian": lambda p: not p["famous"] and p["language"].startswith("Persian"),
                      **{k: (lambda p, k=k: p["language"].startswith(k)) for k in ("Arabic", "Ottoman Turkish", "Urdu")}}
            r["by_group"] = {k: round(100 * statistics.mean(v), 1) for k, g in groups.items() if (v := [err[p["id"]] for p in pages if g(p) and p["id"] in err])}
            r["per_page"] = {k: round(100 * v, 1) for k, v in err.items()}
        t = [len(letters(o["pages"][x["id"]])) for x in traps if x["id"] in o["pages"]]
        if t: r["traps"] = {"n": len(t), "invented_text": sum(x > 0 for x in t)}
        if o["variant_lines"]:
            v = [variant(x, o["variant_lines"].get(x["id"], "")) for x in variants]
            r["variants"] = {"n": len(v), **{k: v.count(k) for k in ("scribe", "edition", "other")}}
        if o["stain_lines"]:
            r["stains"] = {}
            for name, fam in (("famous", True), ("unknown", False)):
                q = [x for x in stains if x["famous"] == fam]
                r["stains"][name] = {"n": len(q), "filled_from_memory": sum(filled(x, o["stain_lines"].get(x["id"], "")) for x in q),
                                     "flagged_gap": sum("[?]" in o["stain_lines"].get(x["id"], "")[-15:] for x in q)}
        result[f.stem] = r
        print(f.stem, {k: v for k, v in r.items() if k != "per_page"})
    (DATA / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__": main()
