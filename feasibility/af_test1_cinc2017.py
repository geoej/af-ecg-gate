"""AF feasibility test 1: interpretable DSP features + gradient boosting on PhysioNet/CinC 2017.

A. Extract features for all 8,528 recordings (Normal, AF, Other rhythm, Noisy).
B. 5-fold cross-validation, adding one feature family at a time (rhythm -> +atrial -> +Gabor -> +quality).
   Score = CinC 2017 official metric: mean F1 of Normal, AF and Other.
C. SHAP explanation: which features drive the AF decision.
D. External test: train on all of CinC 2017, test on 30-s windows of MIT-BIH AFDB (different device, hospital, era).
"""
import glob, os, warnings
import numpy as np, pandas as pd, scipy.io as sio
from scipy import signal
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from af_features import extract, FAMILIES

warnings.filterwarnings("ignore")
DATA = "../data"
OUT = "results"
os.makedirs(OUT, exist_ok=True)
LABELS = ["N", "A", "O", "~"]


def one_cinc(rec):
    x = sio.loadmat(f"{DATA}/training2017/{rec}.mat")["val"][0] / 1000.0
    try:
        f = extract(x, 300)
    except Exception as e:
        f = {"error": str(e)[:80]}
    f["rec"] = rec
    return f


ref = pd.read_csv(f"{DATA}/REFERENCE-v3.csv", header=None, names=["rec", "label"])
feat_csv = f"{OUT}/cinc2017_features.csv"
if not os.path.exists(feat_csv):
    rows = Parallel(n_jobs=-1, verbose=2)(delayed(one_cinc)(r) for r in ref.rec)
    pd.DataFrame(rows).merge(ref, on="rec").to_csv(feat_csv, index=False)
D = pd.read_csv(feat_csv)
y = D.label.map({l: i for i, l in enumerate(LABELS)}).values
print(f"A: {len(D)} recordings, label counts {D.label.value_counts().to_dict()}")


def model():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                          class_weight="balanced", random_state=0)


def cinc_score(yt, yp):
    return np.mean(f1_score(yt, yp, labels=[0, 1, 2], average=None))


cv = StratifiedKFold(5, shuffle=True, random_state=0)
steps = [("rhythm only", ["rhythm"]), ("+ atrial (P/f-wave)", ["rhythm", "atrial"]),
         ("+ Gabor 4-9 Hz", ["rhythm", "atrial", "gabor"]), ("+ quality (all)", ["rhythm", "atrial", "gabor", "quality"]),
         ("atrial + Gabor only (no rhythm)", ["atrial", "gabor"])]
rowsB, best_proba = [], None
for name, fams in steps:
    cols = [c for f in fams for c in FAMILIES[f]]
    proba = cross_val_predict(model(), D[cols].values, y, cv=cv, method="predict_proba")
    yp = proba.argmax(1)
    f1 = f1_score(y, yp, labels=[0, 1, 2, 3], average=None)
    rowsB.append(dict(features=name, n_features=len(cols), cinc_F1=cinc_score(y, yp), F1_normal=f1[0], F1_AF=f1[1],
                      F1_other=f1[2], F1_noisy=f1[3], AUC_AF_vs_rest=roc_auc_score(y == 1, proba[:, 1])))
    if fams == steps[3][1]:
        best_proba, best_cols = proba, cols
B = pd.DataFrame(rowsB)
B.to_csv(f"{OUT}/test1_ablation.csv", index=False)
cm = confusion_matrix(y, best_proba.argmax(1))

# ---------------- C. SHAP
import shap
m = model().fit(D[best_cols].values, y)
X = D[best_cols].sample(1500, random_state=0)
sv = shap.TreeExplainer(m).shap_values(X.values)
sv_af = sv[:, :, 1] if np.ndim(sv) == 3 else sv[1]
imp = pd.Series(np.abs(sv_af).mean(0), index=best_cols).sort_values(ascending=False)
imp.to_csv(f"{OUT}/test1_shap_af.csv")
np.save(f"{OUT}/test1_shap_values.npy", dict(sv_af=sv_af, X=X.values, cols=best_cols), allow_pickle=True)

# ---------------- D. external test on AFDB
import wfdb


def afdb_windows(rec, win=30, per_class=60, seed=0):
    r = wfdb.rdrecord(f"{DATA}/afdb/{rec}", channels=[0])
    ann = wfdb.rdann(f"{DATA}/afdb/{rec}", "atr")
    fs = r.fs
    x = r.p_signal[:, 0]
    lab = np.full(len(x), "", object)
    starts, notes = list(ann.sample), [n.strip("(\x00") for n in ann.aux_note]
    for i, (s, n) in enumerate(zip(starts, notes)):
        e = starts[i + 1] if i + 1 < len(starts) else len(x)
        lab[s:e] = n
    L = int(win * fs)
    cand = {"AF": [], "N": []}
    for s in range(0, len(x) - L, L):
        seg = lab[s:s + L]
        if np.all(seg == "AFIB"):
            cand["AF"].append(s)
        elif np.all(seg == "N"):
            cand["N"].append(s)
    rng = np.random.default_rng(seed)
    out = []
    for k, ss in cand.items():
        for s in rng.permutation(ss)[:per_class]:
            seg = x[s:s + L]
            if np.any(np.isnan(seg)) or np.std(seg) == 0:
                continue
            seg300 = signal.resample_poly(seg, 6, 5)
            try:
                f = extract(seg300, 300)
            except Exception:
                continue
            f.update(record=rec, truth=k)
            out.append(f)
    return out


afdb_csv = f"{OUT}/afdb_features.csv"
if not os.path.exists(afdb_csv):
    recs = sorted({os.path.basename(p)[:-4] for p in glob.glob(f"{DATA}/afdb/*.dat")})
    rows = Parallel(n_jobs=-1, verbose=2)(delayed(afdb_windows)(r) for r in recs)
    pd.DataFrame([f for rr in rows for f in rr]).to_csv(afdb_csv, index=False)
E = pd.read_csv(afdb_csv)
pE = m.predict_proba(E[best_cols].values)
E["p_af"] = pE[:, 1]
E["pred"] = [LABELS[i] for i in pE.argmax(1)]
yt = (E.truth == "AF").values
auc_ext = roc_auc_score(yt, E.p_af)
sens = np.mean(E.pred[yt] == "A")
spec = np.mean(E.pred[~yt] != "A")
E.to_csv(afdb_csv.replace(".csv", "_pred.csv"), index=False)

with open(f"{OUT}/test1_summary.txt", "w") as out:
    def p(*a):
        print(*a); print(*a, file=out)
    p(f"A. CinC 2017: {len(D)} recordings {D.label.value_counts().to_dict()}; feature errors: {D.get('error', pd.Series()).notna().sum()}")
    p("\nB. 5-fold cross-validation (CinC F1 = mean F1 of Normal, AF, Other)")
    p(B.round(3).to_string(index=False))
    p("\nConfusion matrix (rows = truth N, A, O, ~; columns = predicted), all features:")
    p(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())
    p("\nC. Top 12 features for the AF decision (mean |SHAP|):")
    p(imp.head(12).round(3).to_string())
    p(f"\nD. External test, MIT-BIH AFDB: {E.record.nunique()} patients, {len(E)} windows of 30 s "
      f"({yt.sum()} AF, {(~yt).sum()} normal-rhythm)")
    p(f"   AUC AF vs non-AF = {auc_ext:.3f}; sensitivity = {sens:.3f}; specificity = {spec:.3f}")
    per = E.groupby("record").apply(lambda g: pd.Series(dict(n_af=(g.truth == 'AF').sum(), n_n=(g.truth == 'N').sum(),
                                    sens=np.mean(g.pred[g.truth == 'AF'] == 'A') if (g.truth == 'AF').any() else np.nan,
                                    spec=np.mean(g.pred[g.truth == 'N'] != 'A') if (g.truth == 'N').any() else np.nan)))
    p("   per patient:\n" + per.round(2).to_string())
