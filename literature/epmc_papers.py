"""Check which closest prior studies are indexed in Europe PMC."""
from concurrent.futures import ThreadPoolExecutor

from epmc_counts import BASE, QUERIES, search

DOIS = {
    "Rodenas 2015": "10.3390/e17096179",
    "Ben-Moshe 2024 BSPC": "10.1016/j.bspc.2024.106817",
    "Butkuviene 2021": "10.1109/TBME.2021.3067698",
    "RawECGNet 2024": "10.1109/JBHI.2024.3404877",
    "Hammer 2024": "10.22489/CinC.2024.305",
    "Taleban 2026": "10.1016/j.cmpb.2026.109474",
    "Kraft 2025": "10.3390/s25134109",
    "Hoppe 2005": "10.1016/j.jacc.2005.08.048",
    "Saeger 2021": "10.1371/journal.pone.0261571",
    "Stridh 2001": "10.1109/10.900245",
}
TOPICS = {
    "Rodenas 2015": ["base"],
    "Ben-Moshe 2024 BSPC": ["base"],
    "Butkuviene 2021": ["base", "xai"],
    "RawECGNet 2024": ["base", "flutter"],
    "Hammer 2024": ["base", "xai"],
    "Taleban 2026": ["base", "xai"],
    "Kraft 2025": ["base", "xai", "flutter"],
    "Hoppe 2005": ["base", "flutter"],
    "Saeger 2021": ["base", "flutter"],
    "Stridh 2001": ["base"],
}


def check(item):
    name, doi = item
    q = f'DOI:"{doi}"'
    hit = search(q)["hitCount"] > 0
    flags = []
    if hit:
        for t in TOPICS[name]:
            if search(f"({q}) AND {QUERIES[t]}")["hitCount"]:
                flags.append(t)
    return name, hit, flags


def diagnostics():
    q = ('TITLE:"Interpretable RR Interval-Based ECG Rhythm Abnormality'
         ' Detection"')
    res = search(q, 5)["resultList"]["result"]
    return [(r.get("title"), r.get("journalTitle"), r.get("pubYear"),
             r.get("doi")) for r in res]


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        fut = ex.submit(diagnostics)
        for name, hit, flags in ex.map(check, DOIS.items()):
            print(f"{name:20s} in EPMC: {hit!s:5s} matches: {flags}",
                  flush=True)
        print("Diagnostics 2026:", fut.result(), flush=True)
