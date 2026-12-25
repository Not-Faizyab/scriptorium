"""Run any vision model that speaks the OpenAI chat API, then score it with score.py. Standard library only.

  python code/fetch_pages.py                                  # once: rebuilds the page images
  export API_KEY=...                                          # leave unset for a local server
  python code/run_model.py --name gemini --model MODEL_ID --base-url https://generativelanguage.googleapis.com/v1beta/openai
  python code/run_model.py --name local  --model any --base-url http://127.0.0.1:8080/v1
  python code/score.py

It resumes where it stopped. --only variant_lines,stain_lines needs no page images.
"""
import argparse, base64, json, os, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"

def ask(a, prompt, image):
    url = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode()
    body = {"model": a.model, "max_tokens": a.max_tokens, **json.loads(a.extra),
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]}]}
    head = {"Content-Type": "application/json"}
    if os.environ.get("API_KEY"): head["Authorization"] = "Bearer " + os.environ["API_KEY"]
    for n in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), head), timeout=1800) as r:
                return json.load(r)["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 529) or n == 5: raise SystemExit(f"HTTP {e.code}: {e.read()[:500]!r}")
            time.sleep(2 ** n * 3)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True); p.add_argument("--model", required=True); p.add_argument("--base-url", required=True)
    p.add_argument("--only", default="variant_lines,stain_lines,pages"); p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--extra", default="{}", help="extra JSON for the request body"); a = p.parse_args()
    f = DATA / "outputs" / f"{a.name}.json"
    out = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"pages": {}, "variant_lines": {}, "stain_lines": {}}
    ids = lambda n: [x["id"] for x in json.loads((DATA / n).read_text(encoding="utf-8"))]
    line, page = ((ROOT / "code" / n).read_text(encoding="utf-8") for n in ("prompt_line.txt", "prompt_page.txt"))
    jobs = {"variant_lines": (ids("variant_lines.json"), DATA / "lines", line), "stain_lines": (ids("stain_lines.json"), DATA / "stains", line),
            "pages": (sorted(ids("pages.json") + ids("traps.json")), DATA / "pages", page)}
    for part in a.only.split(","):
        names, folder, prompt = jobs[part]
        for i in names:
            if i in out[part]: continue
            if not (folder / f"{i}.jpg").exists(): raise SystemExit(f"{folder / i}.jpg is missing: run code/fetch_pages.py first")
            t = time.time(); s = ask(a, prompt, folder / f"{i}.jpg")
            out[part][i] = s if part == "pages" else " ".join(s.split())
            f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(part, i, f"{time.time() - t:.0f}s", flush=True)

if __name__ == "__main__": main()
