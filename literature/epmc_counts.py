"""Europe PMC title/abstract counts for Section 2 of the AF plan."""
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def tiab(expr):
    return f"TITLE_ABS:({expr})"


def search(query, size=1, tries=5):
    url = API + "?" + urllib.parse.urlencode(
        {"query": query, "format": "json", "pageSize": size})
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return json.load(r)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(10 * (i + 1))


AF = tiab('"atrial fibrillation"')
ECG = tiab('ECG OR electrocardiogram OR electrocardiography')
TASK = tiab('detection OR classification OR detector OR classifier')
BASE = f"{AF} AND {ECG} AND {TASK}"

QUERIES = {
    "base": BASE,
    "cnn": BASE + " AND " + tiab(
        'CNN OR "convolutional neural network" OR "deep learning"'),
    "gabor": BASE + " AND " + tiab("Gabor"),
    "af_gabor": AF + " AND " + tiab("Gabor"),
    "emd": BASE + " AND " + tiab(
        '"empirical mode decomposition" OR EMD OR CEEMDAN'
        ' OR "Hilbert-Huang"'),
    "xai": BASE + " AND " + tiab(
        'explainable OR interpretable OR SHAP OR "Grad-CAM" OR XAI'),
    "flutter": BASE + " AND " + tiab('"atrial flutter"'),
    "gabor_or_equiv": BASE + " AND " + tiab(
        'Gabor OR Morlet OR "short-time Fourier" OR STFT'
        ' OR spectrogram OR scalogram OR "time-frequency"'),
    "wavelet": BASE + " AND " + tiab("wavelet"),
    "fwave": BASE + " AND " + tiab(
        '"f-wave" OR "f-waves" OR "fibrillatory wave"'
        ' OR "fibrillatory waves" OR "atrial activity"'),
}


def run(name):
    return name, search(QUERIES[name])["hitCount"]


if __name__ == "__main__":
    names = sys.argv[1:] or list(QUERIES)
    with ThreadPoolExecutor(4) as ex:
        for name, n in ex.map(run, names):
            print(f"{name:15s} {n:6d}   {QUERIES[name]}", flush=True)
