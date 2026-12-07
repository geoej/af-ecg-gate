"""Create 4_preliminary_test_walkthrough.ipynb."""
from nb_tools import build

cells = [
("md", r"""
# The preliminary test, step by step

**Time:** 2–3 hours. **Goal:** you can explain how the preliminary test in the plan (Section 5) was done, you have reproduced its numbers yourself, and you know its limits.

The test has two halves:

- **Steps 1–7 (one recording at a time).** Follow two real CinC recordings, one normal (A00001) and one AF (A00004), through the code. They go from the raw ECG to 31 numbers, the *features*. This is what `feasibility/af_features.py` does for every recording.
- **Steps 8–11 (all recordings).** Use the feature table of all 8,528 recordings: train a classifier, score it, explain it, and test it on another database (AFDB).
- **Step 12** has checks that you can do yourself, and **Step 13** lists what the results mean and what they do not mean.

The study-guide section for each step is given in brackets, for example *(guide 6.2)*. To run it yourself: kernel **ClearRhythm (feasibility venv)**, then *Run All* (about 5 minutes). Every number is already saved in the file.
"""),
("code", r"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt

AF = Path("../..").resolve()
DATA, FEAS = AF / "data", AF / "feasibility"
sys.path.insert(0, str(FEAS))
import af_features as F            # the feature code used in the plan

plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
labels = pd.read_csv(DATA / "REFERENCE-v3.csv", header=None, names=["rec", "label"])
FS = 300


def load(rec):
    return sio.loadmat(DATA / "training2017" / f"{rec}.mat")["val"][0] / 1000.0


recs = {"A00001": "normal", "A00004": "AF"}
for r in recs:
    print(r, "label in REFERENCE-v3.csv:", labels.set_index("rec").label[r])
"""),
("md", r"""
## Step 1. Load the two recordings *(guide 1.1, 2.1)*

Each recording is one array of numbers in millivolts, at 300 samples per second.
"""),
("code", r"""
raw = {r: load(r) for r in recs}
fig, axes = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
for ax, (r, name) in zip(axes, recs.items()):
    x = raw[r]
    t = np.arange(len(x)) / FS
    ax.plot(t[t < 10], x[t < 10], lw=0.7)
    ax.set_title(f"{r} ({name}): {len(x)} samples = {len(x) / FS:.0f} s", loc="left", fontsize=10)
    ax.set_ylabel("mV")
axes[-1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()
"""),
("md", r"""
## Step 2. Clean the signal: band-pass filter 0.5–40 Hz *(guide 2.3, 2.4, 2.6)*

`F.preprocess` keeps the frequencies from 0.5 to 40 Hz:

- below 0.5 Hz is **baseline wander** (slow drift from breathing and electrode movement);
- above 40 Hz is mostly **muscle noise** and **power-line noise** (50 or 60 Hz).

It is a 2nd-order Butterworth filter applied forwards and backwards (`filtfilt`), so the waves are not shifted in time. This is the "bidirectional Butterworth filter" of Georgi's write-up.
"""),
("code", r"""
x_f = {r: F.preprocess(raw[r], FS) for r in recs}
r = "A00001"
t = np.arange(len(raw[r])) / FS
k = t < 5
plt.figure(figsize=(10, 2.8))
plt.plot(t[k], raw[r][k], lw=0.8, label="raw")
plt.plot(t[k], x_f[r][k], lw=0.8, label="filtered 0.5-40 Hz")
plt.legend(); plt.xlabel("time (s)"); plt.ylabel("mV"); plt.title(f"{r}: before and after filtering")
plt.tight_layout(); plt.show()
print("same length before and after:", len(raw[r]), len(x_f[r]))
"""),
("md", r"""
## Step 3. Find the heartbeats (R-peaks) *(guide 6.1)*

`F.detect_r` first flips the signal if it is upside down (handheld recordings often are), then runs **two** R-peak detectors from the NeuroKit2 library: NeuroKit's own and Pan-Tompkins (1985). The first one is used for all features; the second is used only to check quality (Step 7): if the two disagree, the signal is probably noisy.

The output is a list of **sample numbers**, one per beat. Divide by 300 to get seconds.
"""),
("code", r"""
peaks = {}
for r in recs:
    x, r1, r2 = F.detect_r(x_f[r], FS)
    x_f[r] = x                      # possibly flipped
    peaks[r] = (r1, r2)
    print(f"{r}: {len(r1)} beats (detector 1), {len(r2)} beats (detector 2); "
          f"first 5 R-peaks at samples {r1[:5]} = {np.round(r1[:5] / FS, 2)} s")

fig, axes = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
for ax, r in zip(axes, recs):
    x, r1 = x_f[r], peaks[r][0]
    t = np.arange(len(x)) / FS
    k = t < 10
    ax.plot(t[k], x[k], lw=0.7)
    p = r1[r1 < 10 * FS]
    ax.plot(p / FS, x[p], "rv", ms=6)
    ax.set_title(f"{r} ({recs[r]}): R-peaks", loc="left", fontsize=10); ax.set_ylabel("mV")
axes[-1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()
"""),
("md", r"""
## Step 4. Rhythm features from the RR intervals *(guide 6.2–6.4)*

The **RR interval** is the time from one R-peak to the next. In normal rhythm the RR intervals are nearly equal; in AF they are irregular. `F.rhythm_features` turns the list of RR intervals into 14 numbers:

| Feature | Meaning |
|---|---|
| `n_beats`, `mean_rr`, `hr` | number of beats, mean RR (s), heart rate (beats per minute) |
| `sdnn` | standard deviation of the RR intervals (s) |
| `rmssd` | root mean square of the differences between successive RR intervals (s) |
| `cv` | `sdnn` / `mean_rr` (no unit) |
| `pnn50` | share of successive differences larger than 50 ms |
| `mad_drr_norm` | median of the absolute successive differences, divided by the median RR. Robust to a few ectopic (extra) beats |
| `sampen`, `cosen` | sample entropy of the RR series and its "coefficient" version: how unpredictable the next RR is |
| `sd1`, `sd2`, `sd1_sd2` | width and length of the Poincaré cloud (next RR against this RR) |
| `turning_point_ratio` | share of RR intervals that are a local peak or valley; random series have about 2/3 |
"""),
("code", r"""
rr = {r: np.diff(peaks[r][0]) / FS for r in recs}
for r in recs:
    print(f"{r} first 8 RR intervals (s):", np.round(rr[r][:8], 3))
rhythm = pd.DataFrame({f"{r} ({recs[r]})": F.rhythm_features(rr[r]) for r in recs})
print()
print(rhythm.round(3).to_string())
"""),
("md", r"""
**Check two of them by hand.** RMSSD is "root mean square of successive differences", and pNN50 is "share of successive differences larger than 0.05 s". Both are one line of numpy:
"""),
("code", r"""
for r in recs:
    d = np.diff(rr[r])
    print(f"{r}: RMSSD by hand = {np.sqrt(np.mean(d ** 2)):.4f} s (code: {rhythm.iloc[:, list(recs).index(r)]['rmssd']:.4f}),"
          f"  pNN50 by hand = {np.mean(np.abs(d) > 0.05):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
for ax, r in zip(axes, recs):
    ax.plot(rr[r][:-1], rr[r][1:], "o", ms=4)
    ax.plot([0.3, 1.3], [0.3, 1.3], "k--", lw=0.6)
    ax.set_xlim(0.3, 1.3); ax.set_ylim(0.3, 1.3); ax.set_aspect("equal")
    ax.set_xlabel("RR(n) (s)"); ax.set_ylabel("RR(n+1) (s)"); ax.set_title(f"{r} ({recs[r]}): Poincaré plot")
plt.tight_layout(); plt.show()
"""),
("md", r"""
The normal recording gives a tight "cigar" on the diagonal; the AF recording gives a wide cloud. This is practical step 1 of Georgi's write-up.

## Step 5. Atrial activity: subtract the average heartbeat *(guide 1.2, 4.4)*

The QRS complex and the T-wave are large and almost the same in every beat. The P-wave or the f-waves are small. `F.atrial_features`:

1. cuts a window around every R-peak (250 ms before to 450 ms after), so it gets a matrix *beats × samples*;
2. takes the **median beat** (the template);
3. subtracts the template from every beat. What is left, the **residual**, is mostly atrial activity (and noise).

Then it computes 7 features:

| Feature | Meaning |
|---|---|
| `p_corr` | how similar the P-wave region (250–80 ms before R) of each beat is to the template's P-wave. High in normal rhythm |
| `p_amp_rel` | size of the template's P-wave relative to the QRS |
| `qrs_template_corr` | how similar each beat is to the template |
| `f_power_ratio` | share of the residual's power (1–40 Hz) that lies in 4–9 Hz, the f-wave band |
| `dominant_freq` | frequency of the largest peak of the residual spectrum, 3–12 Hz |
| `organization_index` | share of 3–12 Hz power within ±0.5 Hz of that peak (a narrow peak suggests flutter) |
| `resid_rel_rms` | size of the residual relative to the QRS |
"""),
("code", r"""
atrial, resid = {}, {}
for r in recs:
    atrial[r], resid[r] = F.atrial_features(x_f[r], peaks[r][0], FS, rr[r])
print(pd.DataFrame({f"{r} ({recs[r]})": atrial[r] for r in recs}).round(3).to_string())

a, b = int(0.25 * FS), int(0.45 * FS)
fig, axes = plt.subplots(2, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 2.5]})
for row, r in enumerate(recs):
    ok, M = F._beat_matrix(x_f[r], peaks[r][0], a, b)
    tb = (np.arange(a + b) - a) / FS * 1000
    axes[row, 0].plot(tb, M.T, color="0.7", lw=0.4)
    axes[row, 0].plot(tb, np.median(M, 0), "k", lw=1.5)
    axes[row, 0].axvspan(-250, -80, color="tab:green", alpha=0.15)
    axes[row, 0].set_title(f"{r}: {len(ok)} beats (grey), template (black)", fontsize=9)
    axes[row, 0].set_xlabel("ms from R-peak")
    t = np.arange(len(x_f[r])) / FS
    k = (t > 2) & (t < 7)
    axes[row, 1].plot(t[k], x_f[r][k], lw=0.6, label="ECG")
    axes[row, 1].plot(t[k], resid[r][k] - 1.0, lw=0.6, label="residual (shifted by -1 mV)")
    axes[row, 1].set_title(f"{r} ({recs[r]})", loc="left", fontsize=9); axes[row, 1].legend(fontsize=8, loc="upper right")
axes[1, 1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()
"""),
("md", r"""
Green band: the P-wave region. In the normal recording, all grey beats have the same small bump there; in AF they do not, and the template is flat. The f-waves in the AF residual are hard to see at this scale: they are much smaller than the QRS (guide Figure F03: the R-peak is about 11 times higher). That is why they must be measured, not seen.

## Step 6. Georgi's Gabor filter bank in the T–Q gaps *(guide 4.1–4.4)*

A **Gabor filter** is a short sine wave inside a Gaussian (bell-shaped) window. `F.gabor_bank` uses six of them, at 4, 5, 6, 7, 8 and 9 Hz, each with a window width σ = 0.2 s. It slides each filter along the residual; the output (the **envelope**) is large where the signal oscillates at that frequency for a while.

`F.gabor_features` keeps only the **T–Q gaps**: from 350 ms after one R-peak to 50 ms before the next. That is where the P-wave or the f-waves are, without the QRS and the T-wave. It returns 4 features:

| Feature | Meaning |
|---|---|
| `gabor_tq_rel` | the largest mean envelope in the gaps, relative to the R-peak height |
| `gabor_peak_freq` | the filter frequency (4–9 Hz) with the largest envelope |
| `gabor_flatness` | how equal the six envelopes are (1 = all equal) |
| `gabor_tq_cv` | how much the envelope changes over time in the gaps |
"""),
("code", r"""
gab = {}
fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True)
for ax, r in zip(axes, recs):
    r1 = peaks[r][0]
    env = F.gabor_bank(resid[r], FS)                  # shape: 6 filters x samples
    mask = np.zeros(len(resid[r]), bool)
    for p, q in zip(r1[:-1], r1[1:]):
        s, e = p + int(0.35 * FS), q - int(0.05 * FS)
        if e - s > int(0.1 * FS):
            mask[s:e] = True
    gab[r] = F.gabor_features(x_f[r], resid[r], r1, FS)
    t = np.arange(len(resid[r])) / FS
    k = (t > 2) & (t < 8)
    ax.plot(t[k], resid[r][k], lw=0.6, color="0.5", label="residual")
    ax.plot(t[k], env[2][k] * 5, lw=1.2, color="tab:red", label="6 Hz Gabor envelope (x5)")
    ax.fill_between(t[k], -0.3, 0.3, where=mask[k], color="tab:green", alpha=0.12, label="T-Q gap")
    ax.set_ylim(-0.3, 0.3); ax.set_ylabel("mV")
    ax.set_title(f"{r} ({recs[r]}): envelope array shape {env.shape}", loc="left", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
axes[-1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()
print(pd.DataFrame({f"{r} ({recs[r]})": gab[r] for r in recs}).round(3).to_string())
"""),
("md", r"""
In the AF recording the Gabor envelope is higher in the T–Q gaps than in the normal one (feature `gabor_tq_rel`: 0.011 against 0.007). Look also at the **step-like jumps** in the AF residual. They are where the subtracted beat window ends, 450 ms after each R-peak, and the T–Q gap starts at 350 ms. So the gap contains the edge of the subtraction, and the Gabor filter also responds to this edge. This may be one reason why the untuned Gabor bank adds little. A smooth edge (a taper, guide 3.6) or a later gap start is a planned improvement.

## Step 7. Signal-quality features, and the full set of 31 *(guide 1.3)*

`F.quality_features` describes the recording itself, so that the model can learn the "noisy" class:

| Feature | Meaning |
|---|---|
| `duration_s` | length of the recording |
| `hf_power_frac`, `lf_power_frac` | share of the raw power above 40 Hz (muscle, power line) and below 0.5 Hz (baseline wander) |
| `kurtosis` | how "peaky" the filtered signal is. Clean ECG has sharp R-peaks, so a high kurtosis |
| `flat_frac` | share of samples where the raw signal does not change (clipping or a lost contact) |
| `bsqi` | agreement between the two R-peak detectors of Step 3 (1 = all beats agree) |

`F.extract` runs Steps 2–7 in one call. The next cell runs it again on the two recordings and compares the result with the saved feature table that the plan's numbers come from. If the code is deterministic, the two must agree.
"""),
("code", r"""
D = pd.read_csv(FEAS / "results" / "cinc2017_features.csv")
cols = [c for fam in F.FAMILIES.values() for c in fam]
now = pd.DataFrame({r: F.extract(raw[r], FS) for r in recs}).T[cols]
saved = D.set_index("rec").loc[list(recs), cols]
diff = (now.astype(float) - saved.astype(float)).abs().max(axis=1)
print("largest difference between now and the saved table, per recording:")
print(diff.to_string())
print()
print(now.T.round(3).to_string())
"""),
("md", r"""
## Step 8. The feature table of all 8,528 recordings

The prototype ran `F.extract` on every CinC recording (about 5 minutes on 4 cores) and saved the result. One row per recording, one column per feature, plus the label. **This table is the whole input of the classifier.** The classifier never sees the ECG itself.
"""),
("code", r"""
print("table shape:", D.shape, " (rows = recordings, columns = 31 features + rec + label)")
print("missing values per column (top 5):")
print(D[cols].isna().sum().sort_values(ascending=False).head(5).to_string())
show = ["mad_drr_norm", "pnn50", "p_corr", "f_power_ratio", "gabor_tq_rel", "bsqi"]
print("\nmedian of six features per class:")
print(D.groupby("label")[show].median().loc[["N", "A", "O", "~"]].round(3).to_string())
"""),
("md", r"""
Already in the medians you can see the two clinical criteria: AF (**A**) has a high RR irregularity (`mad_drr_norm`, `pnn50`) and a low P-wave consistency (`p_corr`). AF also has more 4–9 Hz power after beat subtraction (`f_power_ratio`).

Two things are less expected, and worth remembering:

- **The noisy class (~) has the highest Gabor energy** (`gabor_tq_rel` 0.083 against 0.017 for AF). Noise also "resonates" with a 4–9 Hz filter. This is the problem that Georgi's write-up describes ("motion artifacts mimic f-waves"), and one reason why the untuned Gabor bank adds little.
- **`bsqi` is about 0.6 in every class**, also in normal rhythm, where it should be close to 1. Step 12(e) shows why.

`sampen` and `cosen` are missing for 1,234 recordings (too few beats, or no repeated patterns). The tree model handles missing values itself.

## Step 9. The classifier and the cross-validation *(guide 7.1)*

**Classifier.** A gradient-boosted tree model (`HistGradientBoostingClassifier` from scikit-learn): 400 small decision trees, each one correcting the errors of the trees before it. `class_weight="balanced"` gives the rare AF class the same total weight as the common normal class.

**Cross-validation (5-fold).** Split the 8,528 recordings into 5 parts, keeping the class shares the same in each part. Train on 4 parts, predict the 5th, and repeat so that every recording is predicted once by a model that did not see it.

**Scores.**

- **F1** for one class: the balance of *sensitivity* (the share of true AF that is found) and *precision* (the share of AF alarms that are right), from 0 to 1.
- **CinC score**: the mean F1 of Normal, AF and Other (the official 2017 challenge score).
- **AUC** (AF against the rest): the probability that a random AF recording gets a higher AF score than a random non-AF recording. 0.5 is guessing, 1 is perfect.

The next cell repeats the plan's table: add one feature family at a time. It takes 2–4 minutes.
"""),
("code", r"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix

LAB = ["N", "A", "O", "~"]
y = D.label.map({l: i for i, l in enumerate(LAB)}).values


def model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          class_weight="balanced", random_state=0)


cv = StratifiedKFold(5, shuffle=True, random_state=0)
steps = [("rhythm only", ["rhythm"]), ("+ atrial (P/f-wave)", ["rhythm", "atrial"]),
         ("+ Gabor 4-9 Hz", ["rhythm", "atrial", "gabor"]),
         ("+ quality (all 31)", ["rhythm", "atrial", "gabor", "quality"]),
         ("atrial + Gabor only", ["atrial", "gabor"])]
rows, t0 = [], time.time()
for name, fams in steps:
    c = [f for fam in fams for f in F.FAMILIES[fam]]
    proba = cross_val_predict(model(), D[c].values, y, cv=cv, method="predict_proba")
    yp = proba.argmax(1)
    f1 = f1_score(y, yp, labels=[0, 1, 2, 3], average=None)
    rows.append(dict(features=name, n=len(c), cinc_score=f1[:3].mean(), F1_AF=f1[1],
                     AUC_AF=roc_auc_score(y == 1, proba[:, 1])))
    if name.startswith("+ quality"):
        proba_all, cols_all = proba, c
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))
print(f"\n({time.time() - t0:.0f} s)")
print("Plan, Section 5: 0.73/0.72/0.960, 0.77/0.79/0.977, 0.78/0.80/0.975, 0.78/0.79/0.977, 0.60/0.62/0.913")
"""),
("md", r"""
Compare with the plan's table. The numbers should agree to the last digit, because the same data, code and random seeds are used.

**What the table says.** Rhythm alone is already good (AUC 0.96). Adding atrial activity raises AF F1 from 0.72 to 0.79. The Gabor bank, as first implemented, adds almost nothing on top (+0.01). Atrial features alone, without any rhythm information, still reach AUC 0.91.

### Where the errors are
"""),
("code", r"""
cm = pd.DataFrame(confusion_matrix(y, proba_all.argmax(1)), index=[f"true {l}" for l in LAB],
                  columns=[f"pred {l}" for l in LAB])
print(cm.to_string())
"""),
("md", r"""
Read the rows: of 758 true AF recordings, about 595 are found; most misses are called "Other". The biggest error is between **Normal and Other** (hundreds each way). "Other rhythm" is a mixed class, and the CinC labels themselves are uncertain there. For AF the model is quite good.

## Step 10. Which features drive the AF decision: SHAP *(guide 8.1)*

**SHAP** splits each prediction into a contribution from each feature. The mean absolute contribution over many recordings ranks the features. Here the model is trained on all CinC recordings, and SHAP is computed for 1,500 of them (about 1 minute).
"""),
("code", r"""
import shap
t0 = time.time()
m_all = model().fit(D[cols_all].values, y)
X = D[cols_all].sample(1500, random_state=0)
sv = shap.TreeExplainer(m_all).shap_values(X.values)
sv_af = sv[:, :, 1] if np.ndim(sv) == 3 else sv[1]
imp = pd.Series(np.abs(sv_af).mean(0), index=cols_all).sort_values(ascending=False)
fam_of = {c: fam for fam, cs in F.FAMILIES.items() for c in cs}
top = imp.head(12)
plt.figure(figsize=(7, 4))
colors = {"rhythm": "tab:blue", "atrial": "tab:green", "gabor": "tab:red", "quality": "tab:gray"}
plt.barh(top.index[::-1], top.values[::-1], color=[colors[fam_of[c]] for c in top.index[::-1]])
plt.xlabel("mean |SHAP| for the AF class"); plt.title("Top 12 features (blue rhythm, green atrial, red Gabor, grey quality)")
plt.tight_layout(); plt.show()
saved_imp = pd.read_csv(FEAS / "results" / "test1_shap_af.csv", index_col=0).iloc[:, 0]
print("same top 12 as the saved result:", list(top.index) == list(saved_imp.head(12).index), f"({time.time() - t0:.0f} s)")
"""),
("md", r"""
The top two families are exactly the two clinical criteria: **RR irregularity** (`mad_drr_norm`, `pnn50`, turning points) and **P-wave presence** (`p_corr`, `p_amp_rel`). One Gabor feature (`gabor_tq_cv`) is in the top 12.

## Step 11. The external test on AFDB *(plan, Section 5)*

The model trained on **all** CinC recordings (above, `m_all`) predicts the 2,300 AFDB windows. Their features were computed with the same `F.extract` after resampling to 300 Hz (see the data tour, Part C) and saved in `afdb_features.csv`. AFDB was never used for training or for choosing anything in the model.
"""),
("code", r"""
E = pd.read_csv(FEAS / "results" / "afdb_features.csv")
pE = m_all.predict_proba(E[cols_all].values)
E["p_af"], E["pred"] = pE[:, 1], [LAB[i] for i in pE.argmax(1)]
yt = (E.truth == "AF").values
print(f"{E.record.nunique()} patients, {len(E)} windows ({yt.sum()} AF, {(~yt).sum()} normal)")
print(f"AUC = {roc_auc_score(yt, E.p_af):.3f}, sensitivity = {np.mean(E.pred[yt] == 'A'):.3f}, "
      f"specificity = {np.mean(E.pred[~yt] != 'A'):.3f}   (plan: 0.994, 0.94, 0.99)")
per = E.groupby("record").apply(lambda g: pd.Series(dict(
    AF_windows=(g.truth == "AF").sum(), normal_windows=(g.truth == "N").sum(),
    sensitivity=np.mean(g.pred[g.truth == "AF"] == "A") if (g.truth == "AF").any() else np.nan,
    specificity=np.mean(g.pred[g.truth == "N"] != "A") if (g.truth == "N").any() else np.nan)))
print(per.round(2).to_string())
s, p = per.sensitivity.dropna(), per.specificity.dropna()
print(f"\nsensitivity >= 0.9 in {(s >= 0.9).sum()} of {len(s)} patients with AF;"
      f" specificity >= 0.95 in {(p >= 0.95).sum()} of {len(p)} patients with normal rhythm")
"""),
("md", r"""
The three weaker patients for sensitivity are **04936** (0.63), **05121** (0.78) and **06453** (0.43, but only 7 AF windows). In the data tour you saw that 04936 has the most flutter of all records (0.94 h), so its AF may be more "organised" and less irregular. That is a good first case to look at, and a link to objective O5 (flutter).

## Step 12. Checks you can do yourself

These checks test whether the result could be an accident of the method.

**(a) Shuffled labels.** If the labels are shuffled at random, there is nothing to learn, and the score must fall to chance. If it does not, information leaks from the test data into the training data.
"""),
("code", r"""
rng = np.random.default_rng(0)
y_shuf = rng.permutation(y)
proba = cross_val_predict(model(), D[cols_all].values, y_shuf, cv=cv, method="predict_proba")
f1 = f1_score(y_shuf, proba.argmax(1), labels=[0, 1, 2], average=None)
print(f"shuffled labels: CinC score {f1.mean():.3f}, AUC AF {roc_auc_score(y_shuf == 1, proba[:, 1]):.3f}"
      "  (real labels: 0.78 and 0.977)")
"""),
("md", r"""
**(b) Is AFDB separate from training?** Yes: `m_all` is trained on `D` (CinC only); `E` (AFDB) is used only in `predict_proba`. The two databases also come from different devices, countries and decades.

**(c) Is the feature code deterministic?** Step 7 recomputed two recordings and compared them with the saved table.

**(d) Try it yourself.** Change `recs` in the second code cell to another normal/AF pair, for example `{"A00002": "normal", "A00005": "AF"}` (check the labels first), and run Steps 1–7 again.

**(e) A flaw that this walkthrough found: the `bsqi` quality feature.** `bsqi` counts the beats where the two R-peak detectors agree within 50 ms. The next cell measures, for ten recordings, how far apart the two detectors mark the same beat.
"""),
("code", r"""
ten = ["A00001", "A00004"] + list(labels[labels.label == "N"].rec.iloc[1:9])
rows = []
for r in ten:
    x, r1, r2 = F.detect_r(F.preprocess(load(r), FS), FS)
    off = np.array([r2[np.argmin(np.abs(r2 - p))] - p for p in r1]) / FS * 1000
    rows.append(dict(rec=r, label=labels.set_index("rec").label[r],
                     median_offset_ms=np.median(off), share_within_50ms=np.mean(np.abs(off) < 50)))
print(pd.DataFrame(rows).round(2).to_string(index=False))
"""),
("md", r"""
The Pan-Tompkins detector marks every beat **27–67 ms later** than the NeuroKit detector: a fixed delay, not noise. With a 50-ms tolerance, `bsqi` therefore mostly measures this delay. The fix is simple (remove the median delay before matching), but it is not applied here, so that the plan's numbers stay reproducible. It does not change the AF results much: the quality family adds almost nothing for AF (Step 9). It matters for the noise work (objective O2).

## Step 13. What the results mean, and what they do not mean

**They mean:**

1. Interpretable features already give a respectable AF detector (AUC 0.977 in cross-validation, 0.994 on AFDB).
2. Atrial-activity features add real information beyond rhythm (AF F1 0.72 → 0.79).
3. The model's explanations follow the two clinical criteria (Step 10).

**Their limits (say these yourself before someone else does):**

1. **CinC has no patient identifiers.** The cross-validation splits by recording; if one person gave two recordings, they could fall in training and test. The external AFDB test does not have this problem.
2. **The AFDB windows are clean**: entirely AF or entirely normal, no flutter, no other arrhythmias. Real data is harder; the plan adds CPSC 2021, SHDB-AF, PTB-XL and LTAFDB.
3. **The challenge winners scored 0.83**, but on the hidden test set; our 0.78 is cross-validation on the public set, so the two are not directly comparable.
4. **The Gabor bank is untuned** (σ = 0.2 s and 4–9 Hz were set once, not optimised). Tuning it is the first technical task.
5. **Sampling rate**: the prototype works at 300 Hz (CinC's rate); the plan's full pipeline resamples all databases to 250 Hz.
6. **One quality feature is flawed** (`bsqi`, Step 12e) and must be fixed before the noise work.
7. **The Gabor gaps include the edge of the beat subtraction** (Step 6). This is the first thing to fix when tuning the Gabor bank.

## How to explain it in the meeting (about 1 minute)

> "As a first test, I computed 31 interpretable features for each of the 8,528 recordings of the CinC 2017 challenge: rhythm irregularity, P-wave and f-wave activity, Georgi's Gabor filter bank, and signal quality. A gradient-boosted tree model reached an AF AUC of 0.977 in cross-validation, and adding the atrial-activity features clearly helped. Trained only on CinC, it reached AUC 0.994 on the MIT-BIH AF Database, which comes from a different device and hospital. The most important features are RR irregularity and P-wave consistency, the two criteria a cardiologist uses. The Gabor bank is not tuned yet, and the external test used clean windows, so harder tests on four more databases come next."
"""),
]

build(cells, "4_preliminary_test_walkthrough.ipynb")
print("ok")
