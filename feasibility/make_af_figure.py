"""Figure for the AF project plan: what the features see, and the feasibility results."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.io as sio, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from af_features import preprocess, detect_r, atrial_features, gabor_bank

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
DATA = "../data/training2017"
fig = plt.figure(figsize=(12, 8.6))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.1])

for row, (rec, name) in enumerate([("A00001", "Normal rhythm (A00001)"), ("A00004", "Atrial fibrillation (A00004)")]):
    x = preprocess(sio.loadmat(f"{DATA}/{rec}.mat")["val"][0] / 1000, 300)
    x, r, _ = detect_r(x, 300)
    rr = np.diff(r) / 300
    _, resid = atrial_features(x, r, 300, rr)
    env = gabor_bank(resid, 300).max(0)
    t = np.arange(len(x)) / 300
    m = (t >= 2) & (t < 7)
    ax = fig.add_subplot(gs[row, :3])
    ax.plot(t[m], x[m], color="green", lw=.8, label="ECG (filtered 0.5-40 Hz)")
    ax.plot(t[m], 3 * resid[m] - 1.0, color="C0", lw=.8, label="residual after subtracting the average beat (x3)")
    ax.plot(t[m], 20 * env[m] - 2.0, color="C3", lw=1, label="Gabor 4-9 Hz energy of the residual (x20)")
    ax.set_yticks([]); ax.set_title(("(a) " if row == 0 else "(b) ") + name, loc="left", fontweight="bold")
    if row == 0:
        ax.legend(fontsize=7, loc="upper right", ncol=3)
    ax.set_xlabel("seconds" if row == 1 else "")
    ax2 = fig.add_subplot(gs[row, 3])
    ax2.scatter(rr[:-1], rr[1:], s=12, color="green" if row == 0 else "C3")
    lo, hi = 0.3, 1.4
    ax2.plot([lo, hi], [lo, hi], "k:", lw=.6); ax2.set_xlim(lo, hi); ax2.set_ylim(lo, hi)
    ax2.set_xlabel("RR(n) (s)"); ax2.set_ylabel("RR(n+1) (s)")
    ax2.set_title("Poincaré plot: " + ("tight cluster" if row == 0 else "scattered cloud"))

B = pd.read_csv("results/test1_ablation.csv")
ax = fig.add_subplot(gs[2, :2])
lab = ["rhythm\nonly", "+ atrial\n(P/f-wave)", "+ Gabor\n4-9 Hz", "+ signal\nquality", "atrial + Gabor\n(no rhythm)"]
xs = np.arange(len(B))
ax.bar(xs - 0.2, B.cinc_F1, 0.4, label="CinC score (mean F1 of N, AF, Other)", color="#1F3A68")
ax.bar(xs + 0.2, B.F1_AF, 0.4, label="F1 for AF", color="#C0504D")
for i in xs:
    ax.text(i - 0.2, B.cinc_F1[i] + 0.01, f"{B.cinc_F1[i]:.2f}", ha="center", fontsize=7)
    ax.text(i + 0.2, B.F1_AF[i] + 0.01, f"{B.F1_AF[i]:.2f}", ha="center", fontsize=7)
ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=7.5); ax.set_ylim(0.5, 0.9)
ax.axhline(0.83, color="grey", ls="--", lw=.7); ax.text(4.45, 0.835, "2017 winners ~0.83\n(hidden test set)", fontsize=6.5, ha="right")
ax.legend(fontsize=7, loc="upper left"); ax.set_title("(c) CinC 2017, 8,528 recordings, 5-fold cross-validation", loc="left")

imp = pd.read_csv("results/test1_shap_af.csv", index_col=0).iloc[:, 0].head(10)[::-1]
fam = {"mad_drr_norm": "R", "pnn50": "R", "turning_point_ratio": "R", "mean_rr": "R", "cv": "R", "sd1": "R", "sd1_sd2": "R",
       "p_corr": "A", "p_amp_rel": "A", "qrs_template_corr": "A", "resid_rel_rms": "A", "gabor_tq_cv": "G", "flat_frac": "Q"}
col = {"R": "#1F3A68", "A": "#9BBB59", "G": "#C0504D", "Q": "grey"}
ax = fig.add_subplot(gs[2, 2])
ax.barh(range(len(imp)), imp.values, color=[col[fam.get(k, "Q")] for k in imp.index])
ax.set_yticks(range(len(imp))); ax.set_yticklabels(imp.index, fontsize=7)
ax.set_title("(d) What drives the AF decision\n(mean |SHAP|; blue rhythm, green atrial)", loc="left", fontsize=8)

E = pd.read_csv("results/afdb_features_pred.csv")
per = E.groupby("record").apply(lambda g: pd.Series(dict(
    sens=np.mean(g.pred[g.truth == "AF"] == "A") if (g.truth == "AF").any() else np.nan,
    spec=np.mean(g.pred[g.truth == "N"] != "A") if (g.truth == "N").any() else np.nan)))
ax = fig.add_subplot(gs[2, 3])
ax.boxplot([per.sens.dropna(), per.spec.dropna()], tick_labels=["sensitivity", "specificity"], widths=.5)
for i, v in enumerate([per.sens.dropna(), per.spec.dropna()], 1):
    ax.scatter(np.random.default_rng(0).normal(i, .05, len(v)), v, s=8, alpha=.6)
ax.set_ylim(0.3, 1.03)
ax.set_title(f"(e) External test: AFDB, {E.record.nunique()} patients\n(trained on CinC only)", loc="left", fontsize=8)
fig.tight_layout()
fig.savefig("results/af_feasibility_figure.png", dpi=130)
print("saved")
