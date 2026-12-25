"""Rebuild data/pages from the original sources (about 0.8 GB of downloads, not redistributed here).
pip install remotezip pillow lxml"""
import io, json, re, urllib.request, zipfile
from pathlib import Path
from lxml import etree
from PIL import Image, ImageOps
from remotezip import RemoteZip

Image.MAX_IMAGE_PIXELS = None
DATA = Path(__file__).resolve().parent.parent / "data"; OUT = DATA / "pages"; OUT.mkdir(exist_ok=True)
MAKHZAN = "https://zenodo.org/api/records/19861912/files/OpenITI-Makhzan_Data_2026-1-2.zip/content"
load = lambda n: json.loads((DATA / n).read_text(encoding="utf-8"))

def save(im, name): im.thumbnail((1600, 1600)); im.save(OUT / f"{name}.jpg", quality=90)

todo = [p for p in load("pages.json") if not (OUT / f"{p['id']}.jpg").exists()]
if todo:
    with RemoteZip(MAKHZAN) as big:
        inner = {n.rsplit("/", 1)[-1]: n for n in big.namelist()}
        for p in todo:
            z = zipfile.ZipFile(io.BytesIO(big.read(inner[f"Doc{p['makhzan_doc']}.zip"]))); stem = f"{p['makhzan_doc']}_{p['makhzan_part']}"
            xml = next(n for n in z.namelist() if n.endswith(stem + ".xml")); img = next(n for n in z.namelist() if stem in n and not n.endswith(".xml"))
            t = etree.fromstring(z.read(xml)); ns = {"a": t.nsmap[None]}; box = []
            for l in t.iterfind(".//a:TextLine", ns):
                if any((s.get("CONTENT") or "").strip() for s in l.iterfind("a:String", ns)):
                    x, y, w, h = (int(float(l.get(k, 0))) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")); box.append((x, y, x + w, y + h))
            x0, y0, x1, y1 = min(b[0] for b in box), min(b[1] for b in box), max(b[2] for b in box), max(b[3] for b in box)
            mx, my = int(.04 * (x1 - x0)), int(.04 * (y1 - y0)); im = ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(img)))).convert("RGB")
            save(im.crop((max(0, x0 - mx), max(0, y0 - my), min(im.width, x1 + mx), min(im.height, y1 + my))), p["id"]); print(p["id"], p["title"][:50])
for t in load("traps.json"):
    if (OUT / f"{t['id']}.jpg").exists(): continue

    q = urllib.request.Request(re.sub(r"/full/[^/]+/0/", "/full/!1600,1600/0/", t["image"]), headers={"User-Agent": "Mozilla/5.0"})
    im = Image.open(io.BytesIO(urllib.request.urlopen(q, timeout=120).read())).convert("RGB"); a, b, c, d = t["crop_fraction"]
    save(im.crop((int(a * im.width), int(b * im.height), int(c * im.width), int(d * im.height))), t["id"]); print(t["id"], t["volume"])
