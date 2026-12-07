"""Save the abstracts of the papers cited in Section 2 of the plan."""
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

PAPERS = {
    "ortigosa2016": "10.1016/j.medengphy.2016.10.013",
    "stridh2001": "10.1109/10.900245",
    "sbrollini2018": "10.22489/CinC.2018.066",
    "rodenas2015": "10.3390/e17096179",
    "benmoshe2024_bspc": "10.1016/j.bspc.2024.106817",
    "butkuviene2021": "10.1109/TBME.2021.3067698",
    "benmoshe2024_rawecgnet": "10.1109/JBHI.2024.3404877",
    "gupta2026": "10.3390/diagnostics16213561",
    "hammer2024": "10.22489/CinC.2024.305",
    "taleban2026": "10.1016/j.cmpb.2026.109474",
    "suh2022": "arXiv:2211.12702",
    "kraft2025": "10.3390/s25134109",
    "hoppe2005": "10.1016/j.jacc.2005.08.048",
    "saeger2021": "10.1371/journal.pone.0261571",
    "perezalday2020": "10.1088/1361-6579/abc960",
}
OUT = Path("abstracts")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


def openalex(doi):
    w = json.loads(get("https://api.openalex.org/works/https://doi.org/" + doi))
    inv = w.get("abstract_inverted_index") or {}
    words = sorted((p, t) for t, ps in inv.items() for p in ps)
    return w["title"], " ".join(t for _, t in words)


def arxiv(aid):
    xml = get("http://export.arxiv.org/api/query?id_list=" + aid)
    title = re.findall(r"<title>(.*?)</title>", xml, re.S)[1]
    summ = re.findall(r"<summary>(.*?)</summary>", xml, re.S)[0]
    return " ".join(title.split()), " ".join(summ.split())


def europepmc(doi):
    q = urllib.parse.urlencode({"query": f'DOI:"{doi}"', "resultType": "core",
                                "format": "json"})
    res = json.loads(get(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + q))
    hits = res["resultList"]["result"]
    if not hits:
        return None, ""
    txt = re.sub("<[^>]+>", "", hits[0].get("abstractText", ""))
    return hits[0]["title"], txt


for key, pid in PAPERS.items():
    f = OUT / f"{key}.txt"
    if f.exists() and len(f.read_text()) > 300:
        continue
    if pid.startswith("arXiv:"):
        title, ab = arxiv(pid[6:])
        src = "arXiv"
    else:
        title, ab = openalex(pid)
        src = "OpenAlex"
        if len(ab) < 200:
            t2, ab2 = europepmc(pid)
            if len(ab2) > len(ab):
                title, ab, src = t2 or title, ab2, "Europe PMC"
    f.write_text(f"{title}\n{pid}\nsource: {src}\n\n{ab}\n")
    print(f"{key:24s} {src:10s} {len(ab):5d} chars", flush=True)
