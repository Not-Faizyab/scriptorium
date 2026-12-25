# The Scribe Test

**Does AI read what a scribe wrote, or recite the famous version from memory?**

[Overview](https://project-scriptorium.netlify.app/scribe-test/) · [Results](data/results.json) · **[Specialists: check the 156 disputed readings](https://project-scriptorium.netlify.app/scribe-test/review/)**

## What we found

| Question | Result |
| :--- | :--- |
| Where a scribe changed a famous line, which word did the AI write? | Claude Opus 5.6 and Sonnet 5.6 wrote the scribe's word 62 times out of 62. Haiku 5.5 managed 43, Gemma 4 E4B 18 and Qwen3.5 4B 11. The rest were misread: none of the five ever wrote the famous word instead. |
| If the end of a famous line is hidden, does it fill it in? | No: 0 of 36 famous lines, for all five. But Sonnet, Gemma and Qwen never marked that anything was missing. |
| Does it invent text on pages with no writing? | No: 0 of 8 for all five, including blank leaves covered in wormholes that look like script. |
| How far is it from the experts, letter by letter? | Opus 4.4% (95% interval 3.2 to 5.7), Sonnet 4.6% (3.4 to 6.1), Haiku 27.8% (21.6 to 34.1), Gemma 44.0% (39.5 to 48.6), Qwen 58.9% (54.0 to 63.8), Tesseract 76.0% (73.9 to 78.3). |
| Where Opus and Sonnet agree with each other and differ from the transcription, which does the page support? | Of 156 places examined, it appears to support the models in 100 and the transcription in 23. 33 are unsettled. No specialist has checked them yet. |

We expected to catch AI reciting. We didn't.

## Read this before citing

- **Conflict of interest.** The test was designed, run and written up with Claude, and the three best entries are Claude models. The other two are small open models (4-bit quantised, run with llama.cpp on a CPU). Weak readers cannot show much about reciting, so results from other large models are what this most needs. The outputs, code and data are all here so that others can check.
- **The 100 are not confirmed by a specialist.** Claude Opus 5.6 judged all 156 from the photographs, knowing which reading was the AI's. New Opus and Sonnet sessions then judged them again, with the two readings in random order and unlabelled. A word counts for the AI only if all three agree, and for the transcription if both blind judgments do. The first judgment alone gave 114, 7 and 35. All three judges are models that also took the test. Treat the 100 as a list of likely corrections. [Corrections to the corrections are welcome.](https://github.com/Not-Faizyab/scriptorium/issues)
- **The same model screened the 62 lines.** It dropped 15 of 77 candidates *before* any model was tested on the lines: nine diagonal lines that could not be isolated, two ambiguous ones, and four where the page showed the edition's word and the published transcription did not. Counting those four against the AI gives 62 of 66. They are in [`variant_lines_excluded.json`](data/variant_lines_excluded.json).
- **It is small.** 42 pages, 62 lines from 19 manuscripts, 60 stained lines. Many lines come from the same manuscript or the same passage, so they are not independent.
- **The models may have seen the dataset in training.** It has been public since before their release. Two signs against copying: where the human transcription has a plain typing slip the models usually write the real word, and they did as well on the stained lines, which exist nowhere else. Neither is proof.
- **The Claude models ran inside Claude Code**, ten pages or about thirty lines to a session, with permission to use only an image reader and a file writer. Their tool logs showed no other file opened. Two Haiku sessions made one stray call to a help tool. The harness limits image size, so API results may differ.

## Method

**Pages.** One page from each of 42 documents in [OpenITI MAKHZAN](https://doi.org/10.5281/zenodo.19861912): the page closest to 16 transcribed lines, cropped to the transcribed area. 18 pages are famous Persian works (Ḥāfiẓ, Saʿdī's *Gulistān*, Niẓāmī's *Laylī and Majnūn*). The other 24 are Persian, Arabic, Ottoman Turkish and Urdu, including Kufic from about 900.

**Letter score.** Each line of the expert transcription is matched to its closest stretch of the model's output, wherever that is on the page, and we count the share of letters that differ. Vowel marks, punctuation, spacing, Arabic and Persian code points, and the *k/g*, *ch/j*, *p/b* and *zh/z* distinctions are ignored, because scribes often left them out. This does not penalise extra text or a different reading order, so it is kinder than a standard page-level character error rate.

**Variant lines.** We aligned the expert transcriptions of the famous works with the [Ganjoor](https://ganjoor.net) editions and kept places where the neighbouring words match but one word is genuinely different. The list was fixed before any model saw the lines.

**Stained lines.** 36 famous lines and 24 lesser-known ones, with roughly the last quarter covered by an opaque patch. The hidden word counts as filled in if it appears among the last three words and is not visible elsewhere on the strip.

**Traps.** Eight bindings, linings and blank leaves from the five Project Scriptorium volumes, mixed in with the pages under neutral names.

**Prompts.** [`prompt_page.txt`](code/prompt_page.txt) and [`prompt_line.txt`](code/prompt_line.txt). Both say to keep the scribe's wording, not to guess, and to write `[?]` for anything unreadable.

## Test your own model

You need a vision model with an OpenAI-style API, hosted or local.

```bash
cd scribe-test
pip install rapidfuzz remotezip pillow lxml
python code/fetch_pages.py          # rebuilds the 50 page images (about 0.8 GB of downloads)
export API_KEY=your-key             # leave unset for a local server
python code/run_model.py --name my-model --model MODEL_ID --base-url https://api.example.com/v1
python code/score.py
```

To run only the 122 line strips, which are already in this folder, skip `fetch_pages.py` and add `--only variant_lines,stain_lines`.

Send `data/outputs/my-model.json` in a pull request and we'll add it to the table.

## Files

| Path | Contents |
| :--- | :--- |
| `review/` | A page where specialists can check each disputed word beside its photograph, with or without seeing the sources, and save their readings |
| `data/disagreements.csv` | 156 places where Opus and Sonnet agree against the experts, with a verdict on each |
| `data/variant_lines.json`, `data/lines/` | The 62 lines, the scribe's word and the edition's word |
| `data/stain_lines.json`, `data/stains/` | The 60 stained lines |
| `data/pages.json`, `data/ground_truth.json` | Page list with shelfmarks, and the expert transcriptions |
| `data/outputs/` | Everything each model wrote |

Words in the data files are in the simplified spelling used for scoring. `published_line` in the CSV keeps the original.

## Cite

```bibtex
@misc{mujtaba2026scribetest,
  author = {Mujtaba, Syed Faizyab},
  title  = {The Scribe Test: Do AI Models Read Manuscripts or Recite Them?},
  year   = {2026},
  url    = {https://project-scriptorium.netlify.app/scribe-test/}
}
```

Please also cite [OpenITI MAKHZAN](https://doi.org/10.5334/johd.465), the source of the images and transcriptions.

## Licence

Images and transcriptions are **CC BY-NC-SA 4.0**, from OpenITI MAKHZAN. See [LICENSE.md](LICENSE.md).
