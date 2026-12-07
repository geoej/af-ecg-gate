"""Build 2b_literature_search.ipynb: how the literature counts of plan Section 2 are made."""
from nb_tools import build

cells = []
md = lambda s: cells.append(("md", s))
code = lambda s: cells.append(("code", s))

md(r"""
# How the literature search was done, step by step

This notebook repeats every number in Section 2 of the plan, live, from the Europe PMC database. It also shows each search as a link that you can open in a browser, so you can check the numbers without Python.

**Time:** about 45 minutes to read; *Run All* takes about 10 minutes, because Europe PMC answers slowly (30–40 s per search).

**Parts.** A: what Europe PMC is and how a search is written. B: the ten searches, with links. C: run them now and compare with the plan. D: look at what the searches find. E: check the claims of the paragraph under the table. F: papers outside Europe PMC. G: likely questions in the meeting. H: how to do it in the browser in 5 minutes.
""")

md(r"""
## A. Europe PMC and its search language

**Europe PMC** (europepmc.org) is a free search engine for the life-science literature, run by EMBL-EBI in the UK. It contains everything in PubMed (more than 35 million biomedical papers), the full texts of PubMed Central, and many preprints. It does **not** contain most engineering conference papers (for example most *Computing in Cardiology* and IEEE conference papers). This is why the counts are only a description of the biomedical field, not proof of a gap (Part E).

Europe PMC has a web site and a **REST API**: a web address that returns the results as data instead of as a web page. Both use the same search language, so the script and the web site give the same numbers. The script `literature/epmc_counts.py` asks the API for the number of hits (`hitCount`) only.

**The search language, in five rules:**

1. `TITLE_ABS:( … )` searches only the title and the abstract. Without it, a paper would count if a word appeared anywhere, even in its reference list.
2. `"atrial fibrillation"` with quotes is an exact phrase.
3. `OR` inside the brackets: any one of the words is enough. `ECG OR electrocardiogram OR electrocardiography` catches all three spellings.
4. `AND` between the brackets: every block must match.
5. Upper or lower case does not matter. Word endings are listed by hand (`detection OR detector`), so the result does not depend on how the engine treats word endings.

So the base search reads: *title or abstract mentions "atrial fibrillation", AND an ECG word, AND a detection word.* Every other search is the base search AND one more block.
""")

code(r"""
import sys, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from IPython.display import Markdown, display

LIT = Path("../../literature").resolve()
sys.path.insert(0, str(LIT))
import epmc_counts as E          # the script used for the plan

print("AF block:  ", E.AF)
print("ECG block: ", E.ECG)
print("TASK block:", E.TASK)
print()
print("BASE =", E.BASE)
""")

md(r"""
## B. The ten searches, with links

`web_link` makes a Europe PMC web address from a search. Click a link: the web site shows the same search and the number of results at the top of the list (wait a few seconds for it to load).
""")

code(r"""
def web_link(query):
    return "https://europepmc.org/search?query=" + urllib.parse.quote(query)

ADDS = {   # what each search adds to the base search, in words
    "base": "(the base search itself)",
    "cnn": "deep learning or CNN",
    "gabor": "Gabor",
    "af_gabor": "AF and Gabor only (no ECG or detection block)",
    "gabor_or_equiv": "Gabor or a related term (Morlet, STFT, spectrogram, scalogram, time-frequency)",
    "wavelet": "wavelet",
    "emd": "EMD, CEEMDAN or Hilbert-Huang",
    "fwave": "f-waves or atrial activity",
    "xai": "explainable, interpretable, SHAP, Grad-CAM or XAI",
    "flutter": "atrial flutter",
}
rows = [f"| `{k}` | {ADDS[k]} | [open in Europe PMC]({web_link(E.QUERIES[k])}) |" for k in ADDS]
display(Markdown("| name | adds to the base search | link |\n|---|---|---|\n" + "\n".join(rows)))
print("The full text of one search, for example 'gabor':\n", E.QUERIES["gabor"])
""")

md(r"""
## C. Run the searches now, and compare with the plan

The plan's table was made on 3 December 2026. The numbers can only grow, and slowly: Europe PMC adds new papers every day. A small increase (a few papers) is expected. A large change, or a decrease, would mean that the search or the database changed, and would need a closer look.
""")

code(r"""
PLAN_3DEC = {"base": 2162, "cnn": 324, "gabor": 1, "af_gabor": 3, "gabor_or_equiv": 51,
             "wavelet": 70, "emd": 2, "fwave": 63, "xai": 75, "flutter": 125}

t0 = time.time()
with ThreadPoolExecutor(4) as ex:               # 4 at a time; more makes Europe PMC refuse
    today = dict(ex.map(E.run, PLAN_3DEC))
print(f"10 searches in {time.time() - t0:.0f} s")

tab = pd.DataFrame({"plan (3 Dec)": PLAN_3DEC, "today": today})
tab["difference"] = tab["today"] - tab["plan (3 Dec)"]
tab
""")

md(r"""
**What to check:** every difference is 0 or small and positive. On 4 December, three searches had grown by 1 (`base`, `cnn`, `gabor_or_equiv`). This is most likely one new paper that matches all three: a deep-learning detector that uses a time–frequency image.
""")

md(r"""
## D. Look inside: counts measure words, not methods

A count says how many abstracts contain the words. It does not say what the papers did. The only way to know is to read the titles and abstracts. `titles` lists the papers of one search (`pageSize` up to 1,000 per request).
""")

code(r"""
def titles(query, n=25):
    res = E.search(query, size=n)["resultList"]["result"]
    return pd.DataFrame([{"year": r.get("pubYear"), "title": r.get("title", "")[:110],
                          "journal": (r.get("journalTitle") or r.get("bookOrReportDetails", {}).get("publisher", ""))[:30],
                          "doi": r.get("doi", "")} for r in res])

pd.set_option("display.max_colwidth", 120)
for name in ["gabor", "af_gabor", "emd"]:
    print(f"\n=== {name}: {ADDS[name]} ===")
    display(titles(E.QUERIES[name]))
""")

md(r"""
**How to read this.**

- `gabor` (1 paper): the only abstract with AF, ECG, a detection word and "Gabor".
- `af_gabor` (3 papers): only one of them (Ortigosa et al., *Gabor frames for classification of paroxysmal and persistent AF*) uses Gabor functions to *classify* AF. The 2008 paper uses a Gabor expansion to *characterise* AF (terminating versus non-terminating episodes), not to detect it. The 2007 paper matches only because its abstract mentions the "Gabor–Nelson equations", a method of electrocardiography named after a different Gabor, with no Gabor filters at all. So "3 papers" does not mean "3 Gabor AF detectors".
- `emd` (2 papers): neither is an AF detector based on EMD. One detects hypertrophic cardiomyopathy (its abstract mentions AF as a complication); the other uses EMD to find noise in Holter ECGs. HHT methods for AF detection exist mainly in engineering journals, which Europe PMC does not cover.

Now the larger set: the 52 papers with Gabor *or a related* term. Many use a spectrogram or a scalogram as an image for a CNN, which is a different idea from a Gabor filter bank on the T–Q gaps.
""")

code(r"""
equiv = titles(E.QUERIES["gabor_or_equiv"], n=100)
print(len(equiv), "papers")
equiv.sort_values("year", ascending=False).head(20)
""")

md(r"""
## E. Check the claims of the paragraph under the table

The plan says: *"Most of the closest studies are in Europe PMC itself: 8 of the 12 that I checked … Taleban et al. 2026 … is one of the 75 'explainable' papers, and three AF-and-flutter classifiers are among the 125 'flutter' papers."*

Each claim is checked below. A paper is looked up by its DOI (`DOI:"…"`). Then the DOI search is combined with each counted set: if `(DOI) AND (set)` gives 1 hit, the paper is inside that set.
""")

code(r"""
CLOSEST = {   # the 12 closest studies of the building-block table
    "Ortigosa 2016":       "10.1016/j.medengphy.2016.10.013",
    "Stridh 2001":         "10.1109/10.900245",
    "Sbrollini 2018":      "10.22489/CinC.2018.066",
    "Rodenas 2015":        "10.3390/e17096179",
    "Ben-Moshe 2024 BSPC": "10.1016/j.bspc.2024.106817",
    "Butkuviene 2021":     "10.1109/TBME.2021.3067698",
    "RawECGNet 2024":      "10.1109/JBHI.2024.3404877",
    "Hammer 2024":         "10.22489/CinC.2024.305",
    "Taleban 2026":        "10.1016/j.cmpb.2026.109474",
    "Kraft 2025":          "10.3390/s25134109",
    "Hoppe 2005":          "10.1016/j.jacc.2005.08.048",
    "Saeger 2021":         "10.1371/journal.pone.0261571",
}
SETS = {"base": E.QUERIES["base"], "xai": E.QUERIES["xai"], "flutter": E.QUERIES["flutter"],
        "AF block": E.AF, "ECG block": E.ECG, "TASK block": E.TASK}

def check(item):
    name, doi = item
    q = f'DOI:"{doi}"'
    row = {"paper": name, "in Europe PMC": E.search(q)["hitCount"] > 0}
    for s, sq in SETS.items():
        row[s] = (E.search(f"({q}) AND {sq}")["hitCount"] > 0) if row["in Europe PMC"] else None
    return row

t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    found = pd.DataFrame(list(ex.map(check, CLOSEST.items())))
print(f"{time.time() - t0:.0f} s;", found["in Europe PMC"].sum(), "of", len(found), "are in Europe PMC")
found
""")

md(r"""
**What to check:**

- 8 of the 12 are in Europe PMC. The 4 that are not: the two *Computing in Cardiology* papers (Sbrollini, Hammer), Ben-Moshe 2024 in *Biomedical Signal Processing and Control*, and Ródenas 2015 in *Entropy*.
- Taleban 2026 is in `xai` (the 75 "explainable" papers).
- RawECGNet, Kraft and Säger, three classifiers of AF *and* flutter, are in `flutter` (the 125).
- Hoppe 2005 and Stridh 2001 are in Europe PMC but not in `base`. The three "block" columns show why: both match the AF and ECG blocks but not the TASK block. Their abstracts use no detection word, because they *characterise* AF (its frequency, its organisation) rather than detect it. This is a second reason why counts miss relevant work.

So the counted sets already contain close work. A low count does not mean a gap, and a high count does not mean that our exact question is answered. This is why the plan uses a table of the closest studies per building block instead.
""")

md(r"""
## F. Papers outside Europe PMC: OpenAlex

**OpenAlex** (openalex.org) is a free index of more than 250 million works, including IEEE, Elsevier engineering journals, conference papers and arXiv. It was used to find and read the four papers that Europe PMC does not have. Its API returns the abstract as an "inverted index" (each word with its positions); `openalex` puts the words back in order.
""")

code(r"""
import json, urllib.request

def openalex(doi):
    req = urllib.request.Request("https://api.openalex.org/works/https://doi.org/" + doi,
                                 headers={"User-Agent": "research-notebook"})
    w = json.load(urllib.request.urlopen(req, timeout=60))
    inv = w.get("abstract_inverted_index") or {}
    words = " ".join(t for _, t in sorted((p, t) for t, ps in inv.items() for p in ps))
    venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
    return {"title": w["title"][:90], "year": w["publication_year"], "venue": venue,
            "abstract (start)": words[:220] + " …"}

missing = found.loc[~found["in Europe PMC"], "paper"]
pd.DataFrame([openalex(CLOSEST[p]) for p in missing], index=missing)
""")

md(r"""
OpenAlex has no abstract for Ben-Moshe 2024 (some publishers do not share abstracts); it was read in its free preprint, [arXiv:2307.08331](https://arxiv.org/abs/2307.08331). The full abstracts of all 15 papers of plan Section 9 are saved in `literature/abstracts/`, and `2_Literature_check` quotes the sentence of each paper that supports the plan.

## Try it yourself

Change the extra block and run the cell. For example, how many of the base papers mention Holter recordings? Or smartwatches?
""")

code(r"""
extra = E.tiab('Holter')                 # try: 'smartwatch OR wearable', '"atrial activity"', 'Gabor OR Morlet'
q = E.BASE + " AND " + extra
print(E.search(q)["hitCount"], "papers")
display(Markdown(f"[open this search in Europe PMC]({web_link(q)})"))
""")

md(r"""
## G. Likely questions in the meeting, and short answers

**"Is this a systematic review?"** No. It is a scoping check: counts to describe the field, then the closest studies for each building block. A structured search (Scopus, IEEE Xplore and Web of Science, with the search strings recorded) is planned before the first paper is written.

**"Why Europe PMC?"** It is free, it has an API that gives exact counts, and it covers PubMed. Its weakness is the engineering literature, so it was combined with OpenAlex and web searches for the closest studies.

**"Why titles and abstracts only?"** In the full text, a paper would count if it only cited a Gabor paper in its references.

**"How were the building blocks chosen?"** They are the parts of *our* plan that a reviewer could answer with "this has been done": Gabor or time–frequency analysis of atrial activity; f-wave power in the T–Q gaps; rhythm plus atrial features tested on other databases; tests of explanations; AF versus flutter. For each, the closest published studies were searched and read (`2_Literature_check`, Section 1).

**"How do you know there is a gap?"** We do not claim a gap in any single block; each block is published. What we did not find is one study that does three things under one protocol: compares the time–frequency methods on the same features, tests them across databases and noise, and measures whether the explanations stay on the atrial activity. The plan says "I did not find", and the structured search will check it.

**"Could you have missed a paper?"** Yes, and the plan says so. If the structured search finds a close match, the first paper moves its focus to the cross-database and explanation tests.

## H. In the browser, in 5 minutes

1. Open [europepmc.org](https://europepmc.org).
2. Copy the base search from the first code cell of this notebook (the line `BASE = …`) into the search box, and press Enter.
3. The number above the result list is the count (2,163 on 4 December 2026).
4. Add ` AND TITLE_ABS:(Gabor)` at the end: 1 result. Open it and read the abstract.
5. Replace the end with ` AND TITLE_ABS:("atrial flutter")`: 125 results. Sort by date to see the newest.
""")

build(cells, "2b_literature_search.ipynb")
print("ok", len(cells), "cells")
