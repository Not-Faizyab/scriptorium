# Project Scriptorium

Open-access computational paleography archive and zero-dependency IIIF reading environment for digitized South Asian and Islamicate manuscripts and early lithographs.

Across **1,600 scans** held by five research libraries (**Heidelberg, Princeton, Oxford, Cambridge, and Yale**), Project Scriptorium converts unsearchable facsimile images into structured, line-by-line diplomatic transcriptions, academic Roman transliterations, English folio digests, iconographic/codicological notes, and entity indices.

- **Live Archive & IIIF Workstations:** https://project-scriptorium.netlify.app/
- **Harvard Dataverse Collection:** https://dataverse.harvard.edu/dataverse/project-scriptorium
- **Data License:** CC0 1.0 (generated text, transliterations, digests, and annotations)
- **Author:** Syed Faizyab Mujtaba · [ORCID 0009-0002-6448-8132](https://orcid.org/0009-0002-6448-8132)

---

## The Scribe Test

**Does AI read what a scribe wrote, or recite the famous version from memory?** We tested it on 50 pages and 122 lines from manuscripts in Persian, Arabic, Ottoman Turkish and Urdu. The two strongest kept the scribe's own word 62 times out of 62. In 156 other places they agree with each other and differ from the published expert transcription, and we are looking for specialists to check those.

[Overview](https://project-scriptorium.netlify.app/scribe-test/) · [Check the readings](https://project-scriptorium.netlify.app/scribe-test/review/) · [Method, limits and data](scribe-test/) · [Test your own model](scribe-test/#test-your-own-model)

---

## Corpus

Every volume is published with a standalone static reader (`index.html`), structured scan-level records (`corpus.json`), and a single-file UTF-8 diplomatic text edition (`*_complete.txt`).

| Vol. | Holding Library | Shelfmark / ID | Title & Provenance | Script(s) | Scans | Dataset DOI (CC0 1.0) |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **I** | Heidelberg University Library | `aminaddinhan1873` | Amīn al-Dīn Khān, *Mat̤laʿ al-ʿajāʾib* (Lucknow: Munshi Naval Kishore Press, 1873) | Urdu (*Nastaʿlīq*) | 309 | [`10.7910/DVN/IUHCGI`](https://doi.org/10.7910/DVN/IUHCGI) |
| **II** | Princeton University Library | `Garrett no. 82G` | *ʿAjāʾib al-makhlūqāt wa-gharāʾib al-mawjūdāt* (18th-c. India · 152 miniatures) | Indo-Persian (*Nastaʿlīq*) | 502 | [`10.7910/DVN/LWFIY7`](https://doi.org/10.7910/DVN/LWFIY7) |
| **III** | Bodleian Library, University of Oxford | `MS. Elliott 254` | Nūr al-Dīn ʿAbd al-Raḥmān Jāmī, *Bahāristān* (Lahore, 1595 · Akbar's copy) — [Reader](https://project-scriptorium.netlify.app/elliott254/) | Persian (*Nastaʿlīq*) | 159 | [`10.7910/DVN/GSF7H9`](https://doi.org/10.7910/DVN/GSF7H9) |
| **IV** | Cambridge University Library | `MS Add. 10295` | Triveṅgaḍācārya, *Jagat Kautuka Kalpavallī* (Pune, 1821 · arithmetic & logic) | Sanskrit (*Devanāgarī*) + 1821 English | 176 | [`10.7910/DVN/NGJ6CO`](https://doi.org/10.7910/DVN/NGJ6CO) |
| **V** | Beinecke Library, Yale University | `Coptic MS 6` (OID 32496252) | John of Samannūd, *Grammatical Preface and Scala Ecclesiastica*, bound with Abū Isḥāq ibn al-ʿAssāl, *Scala Rimata* (Egypt, 17th c. · Coptic grammar & glossaries) ([Catalog](https://collections.library.yale.edu/catalog/32496252)) — [Reader](https://project-scriptorium.netlify.app/yale32496252/) | Bohairic Coptic + Arabic | 454 | [`10.7910/DVN/YTR2LI`](https://doi.org/10.7910/DVN/YTR2LI) |

> **Note on data quality:** Transcriptions and annotations are **first-pass** vision-language outputs intended for search, discovery, citation staging, and HTR bootstrapping — not critical diplomatic editions replacing consultation of the institutional facsimiles.

---

## Architecture

### 1. IIIF Ingestion & Transcription Pipeline (`*.py`)
Each volume is processed by a standalone asynchronous Python script built on `httpx`, `asyncio`, `pydantic`, and the `google-genai` SDK:

- **IIIF Presentation v2/v3 parsing:** Dynamically resolves canvas lists, folio labels, and working image-API size suffixes (`/full/1500,/0/default.jpg`, `/full/!1500,1500/0/default.jpg`, `/full/max/0/default.jpg`, etc.) and probes Scan 1 for `HTTP 200` before spending API quota.
- **Stub guard:** Aborts execution if a manifest contains fewer than `MIN_EXPECTED_SCANS` (20) canvases so 1–2 leaf sample stubs are rejected automatically.
- **Multi-key 3-tier quota router:** Pools `GEMINI_API_KEY_1..N` across three tiers with per-pair cooldowns, automatic daily-RPD retirement, and transient `503` backoff:
  - **Tier 1 (Flagship VLMs):** 4-page consecutive batching to preserve verse continuity, catchwords, and context across recto/verso turnovers.
  - **Tier 2 (Flash-Lite):** Single-page bulk fallback.
  - **Tier 3 (Gemma 4 VLMs):** High-RPD single-page fallback.
- **Schema enforcement & crash safety:** Structured JSON output validated via Pydantic (`BatchFolioResponse` / `FolioRecord`) and written atomically (`corpus.json.tmp` → `os.replace`) so interrupted runs resume cleanly from the last completed scan.

### 2. Static Reader Workstations (`index.html`)
Every volume directory ships as a self-contained static web app requiring no build step or backend:

- **Direct IIIF viewing:** Pan, wheel/pinch zoom, 90° rotation, grayscale/high-contrast ink enhancement, color inversion, fullscreen, and on-demand full-resolution toggling directly against the holding library's IIIF server.
- **Parallel reading modes:** Side-by-side Original + Roman transliteration, original-script only (automatic RTL/LTR detection), or Roman only, with adjustable font sizing.
- **Diacritic- & script-variant-insensitive search:** Normalizes Latin diacritics, Arabic/Persian/Urdu letter variants (`ي`/`ی`, `ك`/`ک`, `ه`/`ة`/`ہ`), Eastern Arabic numerals, and zero-width joiners. Supports exact-phrase quotes, scoped searches (original / Roman / summary / entities), illumination filters, and `N` / `Shift+N` match stepping.
- **Deep linking & exports:** Hash-routed permalinks (`#scan=`, `#line=`, `#q=`, `#in=`, `#type=`), one-click academic citation generation, per-scan `.txt`/`.json` downloads, and full-volume export.

### 3. Single-File Editions (`*_complete.txt`)
Each volume's `corpus.json` is also published pre-compiled as a single searchable UTF-8 text edition (`*_complete.txt`).

---

## Record Schema (`corpus.json`)

Each scan record follows a uniform JSON structure (script-specific field names vary slightly between earlier and later volumes; readers normalize both automatically):

```json
{
  "page_number": 12,
  "folio_label": "f. 6r",
  "page_type": "manuscript_text",
  "contains_illumination": false,
  "artwork_description": "",
  "original_script_text": "...",
  "roman_transliteration": "...",
  "english_page_summary": "...",
  "historical_entities": ["..."],
  "yale_shelfmark": "Yale University, Beinecke Rare Book & Manuscript Library (OID 32496252 — ...)",
  "image_url": "https://..."
}
```

---

## Usage

### Run a workstation locally
Because browsers block `fetch('corpus.json')` over `file://`, serve any volume folder over HTTP (or drag and drop `corpus.json` onto the setup prompt):

```bash
cd elliott254   # or any volume directory
python -m http.server 8000
# open http://localhost:8000
```

### Run a transcription pipeline
```bash
pip install httpx pydantic google-genai
# Optional: for IIIF endpoints behind strict TLS fingerprinting checks
pip install curl_cffi

export GEMINI_API_KEY_1="your-key"
export GEMINI_API_KEY_2="your-key"  # optional multi-key pool

cd yale32496252
python yale_beinecke.py   # resumable; writes corpus.json atomically
```

On Windows PowerShell, set keys via `$env:GEMINI_API_KEY_1="your-key"`.

---

## Repository Layout

```text
.
├── index.html                  # Master archive catalogue
├── scribe-test/                # Can AI read manuscripts faithfully? Test, data and readings to check
├── elliott254/                 # Vol. III — Oxford Bodleian MS. Elliott 254
├── yale32496252/               # Vol. V   — Yale Beinecke Coptic MS 6 (OID 32496252)
│   ├── corpus.json
│   ├── index.html
│   ├── yale_beinecke.py
│   └── yale32496252_complete.txt
└── ...                         # Vols. I, II, IV (Heidelberg, Princeton, Cambridge)
```

---

## Rights & Attribution

- **Generated corpora & code:** All diplomatic transcriptions, transliterations, English digests, entity indices, and pipeline/reader code authored by Syed Faizyab Mujtaba are released under **CC0 1.0 Universal (Public Domain Dedication)**.
- **`scribe-test/`** contains images and transcriptions from OpenITI MAKHZAN under **CC BY-NC-SA 4.0**, not CC0. See [its licence file](scribe-test/LICENSE.md).
- **Source manuscript images:** Apart from the small crops in `scribe-test/`, no manuscript scans are redistributed in this repository. All facsimiles load live from their holding institutions' IIIF servers and remain governed by each library's respective rights terms (for example, Bodleian Libraries, University of Oxford `MS. Elliott 254` is shared under `CC-BY-NC 4.0`).

---

## Citation

```bibtex
@misc{mujtaba2026scriptorium,
  author       = {Mujtaba, Syed Faizyab},
  title        = {Project Scriptorium: Open-Access Computational Paleography Archive},
  year         = {2026},
  publisher    = {Harvard Dataverse},
  url          = {https://dataverse.harvard.edu/dataverse/project-scriptorium},
  note         = {Live IIIF archive: https://project-scriptorium.netlify.app/ | ORCID: 0009-0002-6448-8132}
}
```

Contact: `notfaizyab@gmail.com`
