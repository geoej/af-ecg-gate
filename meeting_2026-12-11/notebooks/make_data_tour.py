"""Create 3b_data_tour.ipynb."""
from nb_tools import build

cells = [
("md", r"""
# Data tour: what the ECG databases look like on disk

**Time:** about 45 minutes. **Goal:** after this notebook you can explain, in the meeting, what one recording is, how the labels are stored, and how the two downloaded databases differ.

Read the text, look at each output, and run a cell again after you change something (for example, another recording name). Nothing here changes the data.

To run it yourself in Cursor: open this file, choose the kernel **ClearRhythm (feasibility venv)**, then *Run All*. The outputs are already saved in the file, so you can also only read it.

| Part | Database | On disk? |
|---|---|---|
| A | PhysioNet/CinC Challenge 2017 | yes, `data/training2017/` |
| B | MIT-BIH AF Database (AFDB) | yes, `data/afdb/` |
| C | How the prototype made AFDB look like CinC | (uses B) |
| D | PTB-XL | only the label table, `data/ptbxl_database.csv` |
| E | Summary: the data structures | |
"""),
("code", r"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
import wfdb

AF = Path("../..").resolve()          # the AF_project folder
DATA = AF / "data"
plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
print(AF)
print(sorted(p.name for p in DATA.iterdir()))
"""),
("md", r"""
## A. CinC 2017: one short recording per file

The 2017 PhysioNet/Computing in Cardiology Challenge asked: *is this short ECG normal, AF, another rhythm, or too noisy?* The recordings come from a handheld device (AliveCor): the person holds two electrodes with the fingers for about 30 s. This gives **one lead** (one ECG channel).

Each recording has two files:

- `A00001.hea`: the **header**, a short text file that says how to read the data;
- `A00001.mat`: the **signal**, a MATLAB file with one array of numbers.
"""),
("code", r"""
cinc = DATA / "training2017"
files = sorted(cinc.glob("A*.mat"))
print("number of recordings:", len(files))
print("first files:", [f.name for f in files[:3]])
print()
print((cinc / "A00001.hea").read_text())
"""),
("md", r"""
**How to read the header.** First line: record name, **1** signal, sampling rate **300** Hz, **9000** samples. Second line: the file, its format, the gain **1000/mV** (1,000 stored units = 1 millivolt), and the signal name (ECG).

So the recording lasts 9000 / 300 = 30 s. To get millivolts, divide the stored numbers by 1000. This is exactly what the prototype does (`... ["val"][0] / 1000.0`).
"""),
("code", r"""
m = sio.loadmat(cinc / "A00001.mat")
print("keys in the .mat file:", [k for k in m if not k.startswith("__")])
raw = m["val"]
print("type:", type(raw).__name__, " shape:", raw.shape, " dtype:", raw.dtype)
x = raw[0] / 1000.0            # one lead, in mV
fs = 300
print("first 10 values (mV):", np.round(x[:10], 3))
print(f"duration: {len(x) / fs:.1f} s,  min {x.min():.2f} mV,  max {x.max():.2f} mV")
"""),
("md", r"""
**One recording = one 1-D array of numbers** (here 9,000 numbers). Sample number *n* is at time *t = n / 300* seconds (study guide, Section 2.1).

### The labels

The labels are in a separate table: one row per recording, with the name and one letter: **N** normal, **A** AF, **O** other rhythm, **~** too noisy. There are two versions of this table. `training2017/REFERENCE.csv` came with the download; `REFERENCE-v3.csv` is the corrected version that the challenge organisers published later. The prototype uses v3.
"""),
("code", r"""
names = ["rec", "label"]
v3 = pd.read_csv(DATA / "REFERENCE-v3.csv", header=None, names=names)
v1 = pd.read_csv(cinc / "REFERENCE.csv", header=None, names=names)
counts = pd.DataFrame({"REFERENCE.csv (original)": v1.label.value_counts(),
                       "REFERENCE-v3.csv (used)": v3.label.value_counts()})
print(counts.loc[["N", "A", "O", "~"]])
both = v1.merge(v3, on="rec", suffixes=("_orig", "_v3"))
changed = both[both.label_orig != both.label_v3]
print("\nrecordings whose label changed:", len(changed))
print(pd.crosstab(changed.label_orig, changed.label_v3))
"""),
("md", r"""
The v3 counts (5,076 / 758 / 2,415 / 279) are the numbers in the plan. Note the imbalance: only 9% of the recordings are AF. That is why the score is an F1 per class, not plain accuracy (a model that always says "normal" would be 60% "accurate").
"""),
("code", r"""
dur = np.array([sio.loadmat(f)["val"].shape[1] / 300 for f in files])
print(f"duration: min {dur.min():.0f} s, median {np.median(dur):.0f} s, max {dur.max():.0f} s")
print(f"exactly 30 s: {np.mean(dur == 30):.0%} of the recordings")
plt.figure(figsize=(7, 2.5))
plt.hist(dur, bins=50)
plt.xlabel("recording length (s)"); plt.ylabel("recordings")
plt.title("CinC 2017: recording lengths"); plt.tight_layout(); plt.show()
"""),
("code", r"""
fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
titles = {"N": "Normal", "A": "AF", "O": "Other rhythm", "~": "Noisy"}
for ax, lab in zip(axes, ["N", "A", "O", "~"]):
    rec = v3[v3.label == lab].rec.iloc[0]
    sig = sio.loadmat(cinc / f"{rec}.mat")["val"][0] / 1000
    t = np.arange(len(sig)) / 300
    keep = t < 10
    ax.plot(t[keep], sig[keep], lw=0.7)
    ax.set_title(f"{rec}: {titles[lab]}", loc="left", fontsize=10)
    ax.set_ylabel("mV")
axes[-1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()
"""),
("md", r"""
**What to look for.** In the AF recording the beats come at irregular times, and there is no clear P-wave before each beat. The noisy recording has no clean beats at all. The "Other rhythm" class mixes many different arrhythmias. It is the hardest class and causes most errors in the prototype.

## B. AFDB: a few long recordings with rhythm annotations

The MIT-BIH Atrial Fibrillation Database comes from Holter recorders (portable recorders worn for a day) in Boston in the 1980s. It has **23 patients with signals**, about **10 hours each**, **2 leads**, at **250 Hz**. Each record has three files:

- `.hea`: header (as above);
- `.dat`: the signal, stored in a compact binary format;
- `.atr`: the **annotations**, a list of "from this sample on, the rhythm is X".

The `wfdb` library (from PhysioNet) reads all three.
"""),
("code", r"""
afdb = DATA / "afdb"
recs = sorted({p.stem for p in afdb.glob("*.dat")})
print(len(recs), "records:", " ".join(recs))
h = wfdb.rdheader(str(afdb / "04015"))
print(f"\n04015: {h.n_sig} signals {h.sig_name}, {h.fs} Hz, {h.sig_len:,} samples "
      f"= {h.sig_len / h.fs / 3600:.1f} hours, units {h.units}")
"""),
("code", r"""
seg = wfdb.rdrecord(str(afdb / "04015"), sampfrom=0, sampto=10 * 250)
print("p_signal shape:", seg.p_signal.shape, " (samples x leads), in", seg.units)
t = np.arange(seg.p_signal.shape[0]) / seg.fs
fig, axes = plt.subplots(2, 1, figsize=(10, 4), sharex=True)
for i, ax in enumerate(axes):
    ax.plot(t, seg.p_signal[:, i], lw=0.7)
    ax.set_ylabel(f"{seg.sig_name[i]} (mV)")
axes[-1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()
"""),
("md", r"""
A full record is an array of about 9.2 million × 2 numbers. The prototype uses only the first channel (ECG1), because CinC has one lead.

### The rhythm annotations
"""),
("code", r"""
ann = wfdb.rdann(str(afdb / "04015"), "atr")
tab = pd.DataFrame({"sample": ann.sample,
                    "time (min)": np.round(ann.sample / 250 / 60, 1),
                    "rhythm from here": [a.strip("(\x00") for a in ann.aux_note]})
print(tab.head(8).to_string(index=False))
print("...", len(tab), "rhythm changes in this record")
"""),
("md", r"""
Here the labels are **episodes**, not one label per file: each row says where a new rhythm starts. The codes are **N** normal, **AFIB** atrial fibrillation, **AFL** atrial flutter and **J** junctional rhythm (the beat starts near the AV node).

The next cell adds up the hours of each rhythm over all 23 records. The plan says 93 h AF, 139 h normal and 1.6 h flutter.
"""),
("code", r"""
rows = []
for r in recs:
    a = wfdb.rdann(str(afdb / r), "atr")
    n = wfdb.rdheader(str(afdb / r)).sig_len
    starts = list(a.sample) + [n]
    for s, e, lab in zip(starts[:-1], starts[1:], a.aux_note):
        rows.append((r, lab.strip("(\x00"), (e - s) / 250 / 3600))
H = pd.DataFrame(rows, columns=["record", "rhythm", "hours"])
per = H.pivot_table(index="record", columns="rhythm", values="hours",
                    aggfunc="sum", fill_value=0).round(2)
print(per.to_string())
print("\ntotal hours:", H.groupby("rhythm").hours.sum().round(1).to_dict())
"""),
("md", r"""
Note how unequal the records are: some have almost no AF, some almost only AF. Flutter (AFL) is rare. This is why AF *versus* flutter needs other databases (PTB-XL, SHDB-AF).

## C. How the prototype made AFDB look like CinC

The model was trained on CinC (30-s, one lead, 300 Hz). To test it on AFDB, the prototype (`feasibility/af_test1_cinc2017.py`, function `afdb_windows`):

1. cut each record into 30-s windows;
2. kept only windows that are **entirely** AF or **entirely** normal (no mixed windows, no flutter);
3. took at most 60 AF and 60 normal windows per patient, chosen at random;
4. resampled each window from 250 Hz to 300 Hz, so it has 9,000 samples like a CinC recording.

The next cell repeats steps 1–4 for one patient.
"""),
("code", r"""
from scipy import signal
rec = "08378"
r = wfdb.rdrecord(str(afdb / rec), channels=[0])
a = wfdb.rdann(str(afdb / rec), "atr")
x = r.p_signal[:, 0]
lab = np.full(len(x), "", object)
starts = list(a.sample) + [len(x)]
for s, e, n in zip(starts[:-1], starts[1:], a.aux_note):
    lab[s:e] = n.strip("(\x00")
L = 30 * 250
wins = {"AFIB": 0, "N": 0, "mixed or other": 0}
for s in range(0, len(x) - L, L):
    u = set(lab[s:s + L])
    if u == {"AFIB"}:
        wins["AFIB"] += 1
    elif u == {"N"}:
        wins["N"] += 1
    else:
        wins["mixed or other"] += 1
print(rec, "30-s windows:", wins)
w = x[:L]
w300 = signal.resample_poly(w, 6, 5)      # 250 Hz * 6/5 = 300 Hz
print("one window:", w.shape, "at 250 Hz ->", w300.shape, "at 300 Hz")
"""),
("md", r"""
The test set was 2,300 windows from 23 patients (1,073 AF, 1,227 normal). Clean, single-rhythm windows are easier than real life. The plan says this, and lists harder external tests.

## D. PTB-XL: only the label table so far

PTB-XL (Germany) has 21,799 hospital 12-lead ECGs of 10 s each. The signals are not downloaded yet; the table `ptbxl_database.csv` (6 MB) is. Each row is one ECG; the column `scp_codes` holds the diagnostic statements, with a confidence from 0 to 100.
"""),
("code", r"""
P = pd.read_csv(DATA / "ptbxl_database.csv")
print(f"{len(P):,} ECGs from {P.patient_id.nunique():,} patients")
print("example scp_codes:", P.scp_codes.iloc[0])
print("files per ECG:", P.filename_lr.iloc[0], "(100 Hz) and", P.filename_hr.iloc[0], "(500 Hz)")
for code in ["AFIB", "AFLT", "NORM"]:
    n = P.scp_codes.str.contains(f"'{code}'").sum()
    print(f"ECGs with {code}: {n:,}")
"""),
("md", r"""
## E. Summary: the data structures

| Level | What it is | Example |
|---|---|---|
| Sample | one number (voltage, mV) at one time | `x[300]`: the value at t = 1 s in a CinC recording |
| Recording | a 1-D array per lead, plus a sampling rate | CinC: 9,000 numbers at 300 Hz |
| Label | what the experts said, at one of four levels | see below |
| Window | the piece of a recording that the model sees | 30 s, one lead |

The labels come at **four levels**, and every database uses a different one:

- **one label per recording**: CinC 2017 (N, A, O, ~);
- **rhythm episodes** with start samples: AFDB, LTAFDB, CPSC 2021;
- **one label per heartbeat**: LTAFDB and SHDB-AF also have these;
- **diagnostic statements** per ECG, with confidence: PTB-XL.

So "making the databases comparable" (plan, Section 4) means two things: give every window the same shape (one lead, same sampling rate, same length, mV), and map all labels to one short list (normal, AF, flutter, other, noisy).

## Check yourself

1. How long is a CinC recording of 18,000 samples?
2. Why does the AFDB test use only windows that are entirely AF or entirely normal? What does this make easier?
3. Which database would you use to test AF *versus* flutter, and why not AFDB?
4. Change `rec = "08378"` in Part C to `"04936"` and run the cell again. What do you see? (This patient was one of the weaker ones in the external test.)
"""),
]

build(cells, "3b_data_tour.ipynb")
print("ok")
