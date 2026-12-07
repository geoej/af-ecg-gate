"""Build 4b_features_explained.ipynb: each of the 31 features, in words, as a formula and in Python."""
from nb_tools import build

cells = []
md = lambda s: cells.append(("md", s))
code = lambda s: cells.append(("code", s))

md(r"""
# The 31 features: what each one means, and the Python that computes it

The walkthrough (notebook 4) follows the pipeline from the ECG to the result. This notebook slows down at the features. For each feature you get: **in words**, the **formula**, the **line of code** in `feasibility/af_features.py`, a **calculation by hand** that gives the same number, and **what AF does to it**.

**Time:** about 2 hours. Part 0 (30 minutes) is the Python you need to read `af_features.py`. Then one part per feature family. Part 6 shows each feature on all 8,528 recordings, and Part 7 is a one-page summary to keep for the meeting.

The two example recordings are the same as in the walkthrough: CinC A00001 (normal rhythm) and A00004 (AF).
""")

code(r"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal, stats
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

AF = Path("../..").resolve()
DATA, FEAS = AF / "data", AF / "feasibility"
sys.path.insert(0, str(FEAS))
import af_features as F

plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
FS = 300
recs = {"A00001": "normal", "A00004": "AF"}
raw = {r: sio.loadmat(DATA / "training2017" / f"{r}.mat")["val"][0] / 1000.0 for r in recs}
pd.set_option("display.precision", 4)
""")

md(r"""
## Part 0. The Python in `af_features.py`, in eight idioms

The file has one function per family (`rhythm_features`, `atrial_features`, `gabor_features`, `quality_features`) and one function, `extract`, that calls them in order:

```
extract(ecg, fs)
  ├─ preprocess        band-pass filter 0.5–40 Hz          → x
  ├─ detect_r          two R-peak detectors                → r1, r2 (sample numbers)
  ├─ rr = np.diff(r1) / fs                                  → RR intervals in s
  ├─ rhythm_features(rr)                                    → 14 numbers
  ├─ atrial_features(x, r1, fs, rr)                         → 7 numbers + residual
  ├─ gabor_features(x, resid, r1, fs)                       → 4 numbers
  └─ quality_features(raw, x, r1, r2, fs)                   → 5 numbers (+ duration = 6)
```

Each function fills a **dictionary** `f`, for example `f["rmssd"] = …`, and returns it. `feats.update(…)` joins the dictionaries. One recording gives one dictionary of 31 numbers; 8,528 recordings give a table of 8,528 rows.

These eight idioms are all you need to read the file:
""")

code(r"""
# 1. np.diff: the difference between neighbours. R-peaks are sample numbers; RR intervals in s.
r = np.array([100, 370, 640, 930])          # four R-peaks at 300 Hz
rr = np.diff(r) / FS                          # [270, 270, 290] samples -> s
print("1.", rr)

# 2. A comparison gives True/False for every element; the mean of True/False is a share.
d = np.array([0.01, -0.07, 0.02, 0.09])
print("2.", np.abs(d) > 0.05, "-> share:", np.mean(np.abs(d) > 0.05))

# 3. A mask selects elements: here the frequencies from 4 to 9 Hz.
fr = np.arange(0, 12, 1.0)
print("3.", fr[(fr >= 4) & (fr < 9)])

# 4. Slicing: x[a:b] is the samples a, a+1, ..., b-1. One heartbeat around an R-peak p:
x = np.arange(20); p, a, b = 10, 3, 4
print("4.", x[p - a:p + b])

# 5. np.stack of slices: a matrix with one beat per row (used for the average beat).
M = np.stack([x[q - a:q + b] for q in [5, 10, 15]])
print("5.", M.shape, "= (beats, samples per beat)")

# 6. A list comprehension: [expression for item in list if condition].
print("6.", [q * 2 for q in [1, 2, 3] if q != 2])

# 7. Median versus mean: the median ignores one wild value.
v = np.array([0.80, 0.81, 0.79, 0.80, 2.00])
print("7. mean", v.mean().round(3), " median", np.median(v))

# 8. lambda: a one-line function. band(lo, hi) sums the power between lo and hi.
P = np.ones(12)
band = lambda lo, hi: P[(fr >= lo) & (fr < hi)].sum()
print("8.", band(4, 9))
""")

md(r"""
## Part 1. From the ECG to the RR intervals

`extract` first filters the ECG and finds the R-peaks. Everything in Part 2 starts from the **RR intervals**: the times between neighbouring R-peaks, in seconds.
""")

code(r"""
sig = {}
for rec in recs:
    x = F.preprocess(raw[rec], FS)
    x, r1, r2 = F.detect_r(x, FS)
    sig[rec] = dict(x=x, r1=r1, r2=r2, rr=np.diff(r1) / FS)
    print(f"{rec} ({recs[rec]}): {len(r1)} R-peaks; first RR intervals (s):", np.round(sig[rec]['rr'][:8], 3))

fig, axes = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
for ax, rec in zip(axes, recs):
    ax.plot(sig[rec]["rr"], ".-")
    ax.set_title(f"{rec} ({recs[rec]}): RR interval of each beat", loc="left", fontsize=10)
    ax.set_xlabel("beat number"); ax.set_ylabel("RR (s)")
plt.tight_layout(); plt.show()
""")

md(r"""
## Part 2. Rhythm features (14)

All 14 come from the RR intervals only. Notation: $RR_1, \dots, RR_N$ are the intervals; $\Delta RR_i = RR_{i+1} - RR_i$ is the change from one interval to the next (`d = np.diff(rr)` in the code).

### 2a. Level: `n_beats`, `mean_rr`, `hr`

| feature | in words | code |
|---|---|---|
| `n_beats` | number of R-peaks found | `len(rr) + 1` |
| `mean_rr` | average RR interval (s) | `rr.mean()` |
| `hr` | heart rate, beats per minute: $60 / \overline{RR}$ | `60 / rr.mean()` |

**AF:** often a faster rate, but the rate alone does not show AF (exercise also gives a fast rate).

### 2b. Overall spread: `sdnn`, `cv`

| feature | in words | formula | code |
|---|---|---|---|
| `sdnn` | standard deviation of the RR intervals (s) | $\sqrt{\frac{1}{N}\sum (RR_i - \overline{RR})^2}$ | `rr.std()` |
| `cv` | the same, relative to the mean (no unit) | $\text{SDNN} / \overline{RR}$ | `rr.std() / rr.mean()` |

**AF:** large. But a slow change of rate (breathing, a few ectopic beats) also raises SDNN, so it is not specific.

### 2c. Beat-to-beat change: `rmssd`, `pnn50`, `mad_drr_norm`

These look at $\Delta RR$, the change from one beat to the next. In AF every beat differs from the previous one; in normal rhythm the changes are small.

| feature | in words | formula | code |
|---|---|---|---|
| `rmssd` | typical size of the change (s) | $\sqrt{\frac{1}{N-1}\sum \Delta RR_i^2}$ | `np.sqrt(np.mean(d ** 2))` |
| `pnn50` | share of changes larger than 50 ms | share of $\lvert\Delta RR_i\rvert > 0.05$ s | `np.mean(np.abs(d) > 0.05)` |
| `mad_drr_norm` | median size of the change, relative to the median RR | $\text{median}\lvert\Delta RR\rvert / \text{median}(RR)$ | `np.median(np.abs(d)) / np.median(rr)` |

`mad_drr_norm` (MAD-ΔRR) was the most important feature of the test. It uses medians, so one ectopic beat (one very short RR followed by one long RR) hardly changes it, while RMSSD jumps.
""")

code(r"""
def by_hand_basic(rr):
    d = np.diff(rr)
    return {"n_beats": len(rr) + 1, "mean_rr": rr.mean(), "hr": 60 / rr.mean(),
            "sdnn": np.sqrt(np.mean((rr - rr.mean()) ** 2)), "cv": rr.std() / rr.mean(),
            "rmssd": np.sqrt(np.mean(d ** 2)), "pnn50": np.mean(np.abs(d) > 0.05),
            "mad_drr_norm": np.median(np.abs(d)) / np.median(rr)}

code_vals = {rec: F.rhythm_features(sig[rec]["rr"]) for rec in recs}
rows = []
for rec in recs:
    h = by_hand_basic(sig[rec]["rr"])
    for k, v in h.items():
        rows.append({"feature": k, "recording": f"{rec} ({recs[rec]})", "by hand": v, "af_features.py": code_vals[rec][k]})
t = pd.DataFrame(rows).pivot(index="feature", columns="recording", values=["by hand", "af_features.py"])
t.loc[list(by_hand_basic(sig["A00001"]["rr"]))]
""")

md(r"""
**Check:** the "by hand" and "af_features.py" columns are equal. Compare the two recordings: AF has a much larger `rmssd`, `pnn50` and `mad_drr_norm`.

### 2d. The Poincaré plot: `sd1`, `sd2`, `sd1_sd2`

**The plot.** Each point is one pair of neighbouring intervals: $RR_i$ on the horizontal axis, $RR_{i+1}$ on the vertical axis. If two neighbouring intervals are equal, the point lies on the **identity line** $RR_{i+1} = RR_i$ (the diagonal).

- **Normal rhythm:** neighbouring intervals are almost equal, so the points lie close to the diagonal. Slow changes of rate (breathing) move the points *along* the diagonal. The result is a long, thin "cigar".
- **AF:** each interval is unrelated to the previous one. The points scatter in all directions: a round "cloud".

**SD1 and SD2** measure the width and the length of the cloud. Turn the axes by 45°, so that one new axis runs along the diagonal and the other across it:

$$u_i = \frac{RR_{i+1} + RR_i}{\sqrt{2}} \;(\text{along}), \qquad v_i = \frac{RR_{i+1} - RR_i}{\sqrt{2}} \;(\text{across}).$$

- **SD1** = the standard deviation *across* the diagonal = $\text{SD}(v)$ = $\text{SD}(\Delta RR) / \sqrt{2}$. It measures the **short-term, beat-to-beat** variation. It is almost the same as RMSSD divided by $\sqrt{2}$.
- **SD2** = the standard deviation *along* the diagonal = $\text{SD}(u)$. It measures the **long-term** variation (slow changes of rate). The code uses the equivalent formula $\text{SD2} = \sqrt{2\,\text{SDNN}^2 - \text{SD1}^2}$.
- **SD1/SD2** is the shape: small for a thin cigar (normal), close to 1 for a round cloud (AF).

The $\sqrt{2}$ appears because turning the axes by 45° divides a sum or a difference of two values by $\sqrt{2}$ (this keeps distances the same).

Code (in `rhythm_features`):

```python
sd1 = np.std(d) / np.sqrt(2)
sd2 = np.sqrt(max(2 * rr.var() - sd1 ** 2, 1e-12))
f["sd1"], f["sd2"], f["sd1_sd2"] = sd1, sd2, sd1 / sd2
```
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, rec in zip(axes, recs):
    rr = sig[rec]["rr"]
    a_, b_ = rr[:-1], rr[1:]
    u, v = (b_ + a_) / np.sqrt(2), (b_ - a_) / np.sqrt(2)          # the turned axes
    sd1_rot, sd2_rot = v.std(), u.std()
    c = rr.mean()
    ax.plot(a_, b_, "o", ms=4, alpha=0.7)
    lim = [min(rr) - 0.05, max(rr) + 0.05]
    ax.plot(lim, lim, "k--", lw=0.8, label="identity line $RR_{i+1} = RR_i$")
    # the SD1/SD2 ellipse, centred on the mean, axes along and across the diagonal
    th = np.linspace(0, 2 * np.pi, 200)
    ex = c + (sd2_rot * np.cos(th) - sd1_rot * np.sin(th)) / np.sqrt(2)
    ey = c + (sd2_rot * np.cos(th) + sd1_rot * np.sin(th)) / np.sqrt(2)
    ax.plot(ex, ey, "r", lw=1.5)
    ax.annotate("", xy=(c + sd2_rot / np.sqrt(2), c + sd2_rot / np.sqrt(2)), xytext=(c, c),
                arrowprops=dict(arrowstyle="->", color="green", lw=2))
    ax.annotate("", xy=(c - sd1_rot / np.sqrt(2), c + sd1_rot / np.sqrt(2)), xytext=(c, c),
                arrowprops=dict(arrowstyle="->", color="purple", lw=2))
    ax.text(0.03, 0.97, f"SD1 (purple, across) = {sd1_rot * 1000:.0f} ms\nSD2 (green, along) = {sd2_rot * 1000:.0f} ms\n"
            f"SD1/SD2 = {sd1_rot / sd2_rot:.2f}", transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(fc="white", ec="0.7"))
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("$RR_i$ (s)"); ax.set_ylabel("$RR_{i+1}$ (s)")
    ax.set_title(f"{rec} ({recs[rec]})", loc="left"); ax.legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()

for rec in recs:
    rr = sig[rec]["rr"]; a_, b_ = rr[:-1], rr[1:]
    print(f"{rec}: turned axes SD1 = {((b_ - a_) / np.sqrt(2)).std():.4f} s, SD2 = {((b_ + a_) / np.sqrt(2)).std():.4f} s | "
          f"af_features.py SD1 = {code_vals[rec]['sd1']:.4f} s, SD2 = {code_vals[rec]['sd2']:.4f} s")
""")

md(r"""
**Check:** the turned-axes values and the code values agree. SD1 agrees exactly. SD2 differs a little (up to about 15% here), because the code's formula uses the variance of all $N$ intervals, while the turned axes use the $N-1$ pairs; with only 30–40 intervals, one interval at the start or the end matters. Both versions are standard.

**What to say in the meeting:** "SD1 is the beat-to-beat variation, SD2 the slow variation. In normal rhythm SD1 is much smaller than SD2, a thin cigar. In AF they are similar, a round cloud."

**A limit (study guide 6.3):** normal rhythm with frequent ectopic beats also gives a large SD1, because each ectopic beat makes one short and one long interval. That is why median-based features (MAD-ΔRR) and pattern features (below) are needed too.

### 2e. Entropy: `sampen`, `cosen`

**Sample entropy (SampEn)** asks: *if two short stretches of the RR series look alike, do they still look alike one beat later?* In a regular or repeating rhythm, yes: the series is predictable, and SampEn is low. In AF, no: SampEn is high.

The recipe, with pattern length $m = 2$ and tolerance $r$ (the code uses $r = 0.2 \times \text{SDNN}$):

1. Cut the series into all stretches of 2 neighbouring intervals: $(RR_1, RR_2), (RR_2, RR_3), \dots$
2. Two stretches **match** if every pair of corresponding values differs by at most $r$.
3. $B$ = the number of matching pairs of 2-interval stretches.
4. $A$ = the number of those pairs that still match when each stretch is extended to 3 intervals.
5. $\text{SampEn} = -\ln(A / B)$.

If almost every match continues ($A \approx B$), SampEn is close to 0. If few continue, SampEn is large.

**COSEn** (coefficient of sample entropy; Lake and Moorman 2011) corrects SampEn for short recordings and for the heart rate: $\text{COSEn} = \text{SampEn} + \ln(2r) - \ln(\overline{RR})$. It was designed for AF detection in short ECGs.

Code:

```python
r = 0.2 * rr.std() if rr.std() > 0 else 0.02
se = sampen(rr, 2, r)
f["cosen"] = se + np.log(2 * r) - np.log(rr.mean())
```

A small example first, so that you can count by hand:
""")

code(r"""
def count_matches(x, m, r):
    # the same counting as F.sampen, but it returns the pairs too
    n = len(x)
    emb = np.lib.stride_tricks.sliding_window_view(x, m)[: n - 2]     # code uses n - m with m = 2
    pairs = [(i, j) for i in range(len(emb)) for j in range(i + 1, len(emb))
             if np.max(np.abs(emb[i] - emb[j])) <= r]
    return pairs

toy = np.array([0.80, 0.90, 0.80, 0.90, 0.80, 0.90, 0.70])
r = 0.02
B = count_matches(toy, 2, r)
A = count_matches(toy, 3, r)
print("toy series:", toy)
print("2-interval matches (B):", len(B), B)
print("3-interval matches (A):", len(A), A)
print(f"SampEn by hand = -ln({len(A)}/{len(B)}) = {-np.log(len(A) / len(B)):.3f};  F.sampen = {F.sampen(toy, 2, r):.3f}")
""")

md(r"""
The toy series repeats 0.80, 0.90, so most matches continue (low SampEn). Only the last value (0.70) breaks the pattern. Now the two real recordings:
""")

code(r"""
for rec in recs:
    rr = sig[rec]["rr"]
    r = 0.2 * rr.std()
    B, A = len(count_matches(rr, 2, r)), len(count_matches(rr, 3, r))
    if A == 0:
        print(f"{rec} ({recs[rec]}): r = {r * 1000:.1f} ms, B = {B}, A = {A}: SampEn = -ln(0) is undefined "
              f"(code returns {code_vals[rec]['sampen']}, i.e. missing)")
        continue
    se = -np.log(A / B)
    print(f"{rec} ({recs[rec]}): r = {r * 1000:.1f} ms, B = {B}, A = {A}, SampEn = {se:.3f} "
          f"(code {code_vals[rec]['sampen']:.3f}); COSEn = {se + np.log(2 * r) - np.log(rr.mean()):.3f} "
          f"(code {code_vals[rec]['cosen']:.3f})")

D = pd.read_csv(FEAS / "results" / "cinc2017_features.csv")
print("\nShare of CinC recordings where SampEn is missing:",
      D.groupby("label")["sampen"].apply(lambda v: round(v.isna().mean(), 3)).to_dict())
""")

md(r"""
**SampEn can be undefined.** In the AF recording, only 2 pairs of 2-interval stretches match, and neither continues, so $A = 0$ and $-\ln(0)$ is infinite. The code then returns `nan` (missing), and COSEn is missing too. With 30 s of ECG there are only about 30–40 intervals, so this happens often: in about 22% of the AF recordings and 17% of the normal ones (printed above). The classifier accepts missing values (it learns which way to send them), so the test still runs, but the feature is weaker than it could be. Lake and Moorman avoid this by letting $r$ grow until enough matches are found; that is a fix for the next version.
""")

md(r"""
### 2f. Pattern: `turning_point_ratio`

A **turning point** is a beat where the RR series changes direction: the interval was getting longer and now gets shorter, or the opposite. In the code, two neighbouring changes with opposite signs: `d[i] * d[i+1] < 0`.

`turning_point_ratio` = number of turning points / number of possible places. For a completely random series it is about **2/3** (a known result). A smooth rhythm that drifts slowly has few turning points (low ratio). AF is close to 2/3. Ectopic beats make turning points too, but in a typical short–long pattern.

```python
tp = np.sum((d[:-1] * d[1:]) < 0)
f["turning_point_ratio"] = tp / max(len(d) - 1, 1)
```
""")

code(r"""
for rec in recs:
    d = np.diff(sig[rec]["rr"])
    tp = np.sum(d[:-1] * d[1:] < 0)
    print(f"{rec} ({recs[rec]}): {tp} turning points of {len(d) - 1} places = {tp / (len(d) - 1):.3f} "
          f"(code {code_vals[rec]['turning_point_ratio']:.3f}; random series: 0.667)")

rng = np.random.default_rng(0)
d = np.diff(rng.normal(0.8, 0.1, 10000))
print("random series of 10,000 intervals:", round(np.mean(d[:-1] * d[1:] < 0), 3))
""")

md(r"""
## Part 3. Atrial-activity features (7)

These measure the P-wave and the f-waves. The idea (study guide 4.4): take the **median heartbeat** (the template), then

- compare each beat's P-wave region with the template's (is the same P-wave before every beat?);
- subtract the template from every beat. What is left, the **residual**, contains what is *not* the same in every beat: the f-waves in AF, and noise.

Beat window: from 250 ms before each R-peak to 450 ms after it (`a = 0.25 s`, `b = 0.45 s`). The **P-wave region** of the window is from 250 ms to 80 ms before the R-peak.

The figure below puts all beats of each recording on top of each other, aligned on the R-peak. This is the best way to see a P-wave: a real P-wave sits at the same place before every beat, so the lines overlap. f-waves are not tied to the beats, so they do not overlap.
""")

code(r"""
atr = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
for ax, rec in zip(axes, recs):
    x, r1, rr = sig[rec]["x"], sig[rec]["r1"], sig[rec]["rr"]
    f_atr, resid = F.atrial_features(x, r1, FS, rr)
    a, b = int(0.25 * FS), int(0.45 * FS)
    ok, M = F._beat_matrix(x, r1, a, b)
    tmpl = np.median(M, axis=0)
    atr[rec] = dict(f=f_atr, resid=resid, M=M, tmpl=tmpl, a=a, b=b, ok=ok)
    t = (np.arange(-a, b)) / FS * 1000
    for m in M:
        ax.plot(t, m, color="0.6", lw=0.5, alpha=0.6)
    ax.plot(t, tmpl, "k", lw=2, label="median beat (template)")
    ax.axvspan(-250, -80, color="orange", alpha=0.2, label="P-wave region")
    ax.set_xlabel("time from the R-peak (ms)"); ax.set_ylabel("mV")
    ax.set_title(f"{rec} ({recs[rec]}): {len(M)} beats on top of each other", loc="left", fontsize=10)
    ax.set_ylim(np.percentile(M, 0.5) - 0.1, np.percentile(M, 99.5) + 0.1)
    ax.legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.show()
""")

md(r"""
**Read the figure.** Normal (left): in the orange region, the grey lines follow one shape, the P-wave, so the template has a clear bump. AF (right): the grey lines in the orange region go up and down at different times; their median is almost flat. That is "no P-wave, f-waves instead".

### The seven features

| feature | in words | code (in `atrial_features`) | expected in AF |
|---|---|---|---|
| `p_corr` | how similar each beat's P-region is to the template's: median correlation | `np.nanmedian([np.corrcoef(m[pa:pb], pt)[0, 1] for m in M])` | lower |
| `p_amp_rel` | size of the template's P-wave (peak-to-peak), relative to the QRS size | `np.ptp(tmpl[pa:pb]) / qrs_amp` | lower |
| `qrs_template_corr` | how similar each whole beat is to the template: median correlation | `np.nanmedian([np.corrcoef(m, tmpl)[0, 1] for m in M])` | slightly lower; low in noise |
| `f_power_ratio` | share of the residual's power that lies at 4–9 Hz | `band(4, 9) / band(1, 40)` (Welch spectrum) | higher |
| `dominant_freq` | the frequency (3–12 Hz) where the residual has the most power | `fr[sel][np.argmax(P[sel])]` | 4–9 Hz (see Part 6) |
| `organization_index` | share of the 3–12 Hz power within ±0.5 Hz of the dominant frequency | `P[near peak].sum() / P[sel].sum()` | low in AF, high in flutter (see Part 6) |
| `resid_rel_rms` | size of the residual (standard deviation), relative to the QRS size | `np.std(resid) / qrs_amp` | higher |

`qrs_amp` is the peak-to-peak size of the template within ±50 ms of the R-peak: dividing by it removes the difference in size between people and devices (study guide 1.2, the R-peak table).

*Correlation* (Pearson) is a number from −1 to 1: 1 means the same shape (whatever the size), 0 means unrelated shapes.
""")

code(r"""
rows = {}
for rec in recs:
    A_ = atr[rec]; M, tmpl, a = A_["M"], A_["tmpl"], A_["a"]
    pa, pb = 0, a - int(0.08 * FS)
    pt = tmpl[pa:pb] - tmpl[pa:pb].mean()
    qrs_amp = np.ptp(tmpl[a - int(0.05 * FS):a + int(0.05 * FS)])
    pc = [np.corrcoef(m[pa:pb], pt)[0, 1] for m in M if np.std(m[pa:pb]) > 0]
    fr, P = signal.welch(A_["resid"], FS, nperseg=min(len(A_["resid"]), 4 * FS))
    band = lambda lo, hi: P[(fr >= lo) & (fr < hi)].sum()
    sel = (fr >= 3) & (fr <= 12)
    dfq = fr[sel][np.argmax(P[sel])]
    hand = {"p_corr": np.nanmedian(pc), "p_amp_rel": np.ptp(tmpl[pa:pb]) / qrs_amp,
            "qrs_template_corr": np.nanmedian([np.corrcoef(m, tmpl)[0, 1] for m in M]),
            "f_power_ratio": band(4, 9) / band(1, 40), "dominant_freq": dfq,
            "organization_index": P[sel & (np.abs(fr - dfq) <= 0.5)].sum() / P[sel].sum(),
            "resid_rel_rms": np.std(A_["resid"]) / qrs_amp}
    for k, v in hand.items():
        rows[(k, f"{rec} by hand")] = v
        rows[(k, f"{rec} code")] = A_["f"][k]
    A_["spec"] = (fr, P)
pd.Series(rows).unstack()
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
for ax, rec in zip(axes, recs):
    fr, P = atr[rec]["spec"]
    ax.semilogy(fr, P, lw=1)
    ax.axvspan(4, 9, color="red", alpha=0.15, label="4–9 Hz (f-wave band)")
    ax.set_xlim(0, 20); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("power (mV²/Hz)")
    ax.set_title(f"{rec} ({recs[rec]}): spectrum of the residual", loc="left", fontsize=10)
    ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Read the spectra.** The AF residual has more of its power in the red band (the f-waves). This is `f_power_ratio`. The spectrum is calculated with **Welch's method**: the residual is cut into 4-s pieces, the spectrum of each piece is calculated, and the spectra are averaged. Averaging makes the spectrum less noisy (study guide 2.2).

## Part 4. Gabor features (4)

**A Gabor filter** is a short sine wave at one frequency, with a bell-shaped (Gaussian) envelope: $g(t) = e^{-t^2 / (2\sigma^2)} \, e^{i 2\pi f_0 t}$, with $\sigma = 0.2$ s. Sliding it along the residual (a *convolution*) gives, at each moment, how strongly the signal oscillates at $f_0$ near that moment: the **envelope**. The **bank** is six such filters, at 4, 5, 6, 7, 8 and 9 Hz.

The features use only the **T–Q gaps** (from 350 ms after an R-peak to 50 ms before the next), where the f-waves are not hidden under the QRS and T-wave.
""")

code(r"""
sigma, f0 = F.GABOR_SIGMA, 6.0
tg = np.arange(-3 * sigma, 3 * sigma, 1 / FS)
g = np.exp(-tg ** 2 / (2 * sigma ** 2)) * np.exp(2j * np.pi * f0 * tg)
fig = plt.figure(figsize=(12, 5.5))
ax0 = fig.add_subplot(2, 3, (1, 4))
ax0.plot(tg, g.real, label="real part"); ax0.plot(tg, np.abs(g), "k--", label="envelope (Gaussian)")
ax0.set_title("one Gabor filter: 6 Hz, σ = 0.2 s", loc="left", fontsize=10); ax0.set_xlabel("s"); ax0.legend(fontsize=8)

rec = "A00004"
x, r1, resid = sig[rec]["x"], sig[rec]["r1"], atr[rec]["resid"]
env = F.gabor_bank(resid, FS)
mask = np.zeros(len(x), bool)
for p, q in zip(r1[:-1], r1[1:]):
    s_, e_ = p + int(0.35 * FS), q - int(0.05 * FS)
    if e_ - s_ > int(0.1 * FS):
        mask[s_:e_] = True
t = np.arange(len(x)) / FS
w = (t > 1) & (t < 7)
ax1 = fig.add_subplot(2, 3, (2, 3))
ax1.plot(t[w], resid[w], color="0.4", lw=0.7)
ax1.fill_between(t[w], -0.15, 0.15, where=mask[w], color="green", alpha=0.12, label="T–Q gaps (the mask)")
ax1.set_ylim(-0.15, 0.15); ax1.set_ylabel("mV"); ax1.legend(fontsize=8, loc="upper right")
ax1.set_title(f"{rec} (AF), 1–7 s: the residual (ECG minus the average beat)", loc="left", fontsize=10)
ax2 = fig.add_subplot(2, 3, (5, 6), sharex=ax1)
for i_, fq in enumerate(F.GABOR_FREQS):
    ax2.plot(t[w], env[i_][w], lw=1, label=f"{fq:.0f} Hz")
top = env[:, w].max()
ax2.fill_between(t[w], 0, top, where=mask[w], color="green", alpha=0.12)
ax2.set_ylabel("envelope (mV)"); ax2.set_xlabel("time (s)"); ax2.legend(fontsize=8, ncol=6, loc="upper right")
ax2.set_title("the six Gabor envelopes; the features average them inside the green gaps only", loc="left", fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
| feature | in words | code (in `gabor_features`) |
|---|---|---|
| `gabor_tq_rel` | the largest average envelope in the gaps (over the 6 frequencies), relative to the R-peak height | `tq.max() / qrs_amp`, with `tq = env[:, mask].mean(axis=1)` |
| `gabor_peak_freq` | the frequency of that largest envelope (Hz) | `GABOR_FREQS[np.argmax(tq)]` |
| `gabor_flatness` | how even the 6 values are: geometric mean / arithmetic mean (1 = all equal, smaller = one frequency dominates) | `stats.gmean(tq) / tq.mean()` |
| `gabor_tq_cv` | how much the strongest envelope varies over time inside the gaps (coefficient of variation) | `std(env.max) / mean(env.max)` over the mask |

**AF:** `gabor_tq_rel` higher. **Flutter** (one regular wave): one frequency dominates, so `gabor_flatness` should be lower. Two weaknesses of this first version are shown in the walkthrough (Step 12): the gaps start at +350 ms but the subtracted beat ends at +450 ms, so the gap contains the edge of the subtraction; and noise also has energy at 4–9 Hz. You can see the first one in the figure above: inside each green gap, about 100 ms after it starts, the residual jumps. That jump is the end of the subtracted beat, and the Gabor envelopes respond to it.
""")

code(r"""
rows = {}
for rec in recs:
    x, r1, resid = sig[rec]["x"], sig[rec]["r1"], atr[rec]["resid"]
    env = F.gabor_bank(resid, FS)
    mask = np.zeros(len(x), bool)
    for p, q in zip(r1[:-1], r1[1:]):
        s, e = p + int(0.35 * FS), q - int(0.05 * FS)
        if e - s > int(0.1 * FS):
            mask[s:e] = True
    tq = env[:, mask].mean(axis=1)
    qrs_amp = np.median(np.abs(x[r1]))
    top = env[:, mask].max(axis=0)
    hand = {"gabor_tq_rel": tq.max() / qrs_amp, "gabor_peak_freq": F.GABOR_FREQS[np.argmax(tq)],
            "gabor_flatness": stats.gmean(tq) / tq.mean(), "gabor_tq_cv": top.std() / top.mean()}
    code_g = F.gabor_features(x, resid, r1, FS)
    for k, v in hand.items():
        rows[(k, f"{rec} by hand")] = v
        rows[(k, f"{rec} code")] = code_g[k]
    print(f"{rec}: mean envelope in the gaps at 4..9 Hz (mV):", np.round(tq, 4))
pd.Series(rows).unstack()
""")

md(r"""
## Part 5. Signal-quality features (6)

These do not describe the heart. They say whether the recording can be trusted, and they help the model to recognise the CinC class "noisy".

| feature | in words | code (in `quality_features`) |
|---|---|---|
| `duration_s` | length of the recording (s) | `len(raw) / fs` |
| `hf_power_frac` | share of the raw signal's power above 40 Hz (muscle noise, power line) | `P[fr > 40].sum() / P.sum()` |
| `lf_power_frac` | share of the power below 0.5 Hz (baseline wander: breathing, movement) | `P[fr < 0.5].sum() / P.sum()` |
| `kurtosis` | how "peaky" the filtered signal is. A clean ECG is mostly flat with sharp R-peaks: high kurtosis. Noise is spread out: low kurtosis | `stats.kurtosis(x)` |
| `flat_frac` | share of samples where the raw signal does not change at all (electrode off, signal clipped) | `np.mean(np.abs(np.diff(raw)) < 1e-6)` |
| `bsqi` | how often two different R-peak detectors agree (within 50 ms) | `2 * matches / (len(r1) + len(r2))` |

**A known flaw (walkthrough, Step 12e):** the two detectors mark the same beat 27–67 ms apart (one marks the top of the R-peak, the other an earlier point). With a 50-ms tolerance, `bsqi` then mostly measures this fixed delay, not the quality. It must be fixed before the noise work (objective O2).
""")

code(r"""
rows = {}
for rec in recs:
    rw, x, r1, r2 = raw[rec], sig[rec]["x"], sig[rec]["r1"], sig[rec]["r2"]
    fr, P = signal.welch(rw - rw.mean(), FS, nperseg=min(len(rw), 4 * FS))
    m = sum(np.min(np.abs(r2 - p)) < 0.05 * FS for p in r1)
    hand = {"duration_s": len(rw) / FS, "hf_power_frac": P[fr > 40].sum() / P.sum(),
            "lf_power_frac": P[fr < 0.5].sum() / P.sum(), "kurtosis": stats.kurtosis(x),
            "flat_frac": np.mean(np.abs(np.diff(rw)) < 1e-6), "bsqi": 2 * m / (len(r1) + len(r2))}
    code_q = F.quality_features(rw, x, r1, r2, FS)
    code_q["duration_s"] = len(rw) / FS
    for k, v in hand.items():
        rows[(k, f"{rec} by hand")] = v
        rows[(k, f"{rec} code")] = code_q[k]
    off = np.array([r2[np.argmin(np.abs(r2 - p))] - p for p in r1]) / FS * 1000
    print(f"{rec}: detector 2 minus detector 1, median {np.median(off):.0f} ms")
pd.Series(rows).unstack()
""")

md(r"""
## Part 6. Each feature on all 8,528 recordings

One recording says little. The table `feasibility/results/cinc2017_features.csv` has the 31 features of every CinC recording. The median of each feature per class shows what the model can use. Classes: **N** normal, **A** AF, **O** other rhythm, **~** noisy.
""")

code(r"""
D = pd.read_csv(FEAS / "results" / "cinc2017_features.csv")
order = ["N", "A", "O", "~"]
cols = [c for fam in F.FAMILIES.values() for c in fam]
med = D.groupby("label")[cols].median().T[order]
med.insert(0, "family", [fam for fam, cs in F.FAMILIES.items() for _ in cs])
med["A / N"] = (med["A"] / med["N"]).round(2)
print(D.label.value_counts()[order].to_dict())
med
""")

code(r"""
show = ["mad_drr_norm", "sd1_sd2", "sampen", "p_corr", "f_power_ratio", "gabor_tq_rel"]
fig, axes = plt.subplots(1, len(show), figsize=(15, 3.2))
for ax, c in zip(axes, show):
    data = [D.loc[D.label == k, c].dropna() for k in order]
    lo, hi = np.nanpercentile(D[c], [1, 99])
    ax.boxplot([d.clip(lo, hi) for d in data], showfliers=False)
    ax.set_xticks(range(1, len(order) + 1), order)
    ax.set_title(c, fontsize=10)
plt.suptitle("Six features by class (boxes: middle half of the recordings; line: median)", y=1.03, fontsize=11)
plt.tight_layout(); plt.show()
""")

md(r"""
**Read the boxes.** The rhythm features (`mad_drr_norm`, `sd1_sd2`, `sampen`) separate AF (A) from normal (N) well. "Other rhythm" (O) looks like normal on some features (`mad_drr_norm`) and like AF on others (`sd1_sd2`, because ectopic beats widen the Poincaré cloud): this is why O is the hardest class. `p_corr` is lower in AF, and `f_power_ratio` is higher, as expected. `gabor_tq_rel` is highest in the noisy class (~): the first version of the Gabor bank also responds to noise.

**Not every feature works as designed.** Look at the medians table: `dominant_freq` has a median of 3.5 Hz in AF, not 4–9 Hz, and `organization_index` is about the same in all classes. The reason is the residual: below 4 Hz it still contains leftovers of the T-wave and of baseline wander, and these are often stronger than the f-waves. So the strongest peak in 3–12 Hz is often a leftover. Only 38% of the AF recordings have their peak inside 4–9 Hz (14% of the normal ones). Two fixes for the next version: search the peak only in 4–12 Hz, and remove the leftovers better (a longer template, or a high-pass filter on the residual). The same leftovers are one reason why the Gabor bank adds little so far. In the meeting, this is a good example of what "tuning the atrial features" means.

## Part 7. One-page summary for the meeting

The table below is generated from the medians above. Keep it next to you in the meeting.
""")

code(r"""
WORDS = {
 "n_beats": "number of beats", "mean_rr": "average RR (s)", "hr": "heart rate (/min)",
 "sdnn": "spread of RR (s)", "rmssd": "typical beat-to-beat change (s)", "cv": "spread of RR / mean",
 "pnn50": "share of changes > 50 ms", "mad_drr_norm": "median beat-to-beat change / median RR",
 "sampen": "unpredictability of RR", "cosen": "SampEn corrected for short ECGs",
 "sd1": "Poincaré width: beat-to-beat (s)", "sd2": "Poincaré length: slow (s)",
 "sd1_sd2": "Poincaré shape (1 = round cloud)", "turning_point_ratio": "share of direction changes (random = 0.67)",
 "p_corr": "same P-wave before every beat?", "p_amp_rel": "P-wave size / QRS size",
 "qrs_template_corr": "beats similar to the average beat?", "f_power_ratio": "residual power at 4–9 Hz (share)",
 "dominant_freq": "main residual frequency (Hz)", "organization_index": "power near the main frequency (share)",
 "resid_rel_rms": "residual size / QRS size", "gabor_tq_rel": "Gabor 4–9 Hz energy in gaps / R height",
 "gabor_peak_freq": "Gabor frequency with most energy (Hz)", "gabor_flatness": "Gabor energy even over 4–9 Hz? (1 = even)",
 "gabor_tq_cv": "Gabor energy variation over time", "duration_s": "length (s)",
 "hf_power_frac": "power > 40 Hz (muscle noise)", "lf_power_frac": "power < 0.5 Hz (baseline wander)",
 "kurtosis": "peakiness (clean ECG = high)", "flat_frac": "share of flat samples", "bsqi": "two detectors agree? (flawed)"}
summary = pd.DataFrame({"family": med["family"], "in words": [WORDS[c] for c in med.index],
                        "normal (median)": med["N"].round(3), "AF (median)": med["A"].round(3)})
summary
""")

build(cells, "4b_features_explained.ipynb")
print("ok", len(cells), "cells")
