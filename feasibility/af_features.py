"""Interpretable ECG features for atrial-fibrillation (AF) detection.

Four families, each tied to something a cardiologist looks at:
  rhythm   - irregularity of the RR intervals (time between heartbeats)
  atrial   - presence of P-waves / f-waves after subtracting the average heartbeat
  gabor    - energy of a 4-9 Hz Gabor filter bank in the gap between beats (Georgi's idea)
  quality  - is the recording clean enough to trust (for the "noisy" class)
"""
import numpy as np
from scipy import signal, stats
import neurokit2 as nk

GABOR_FREQS = np.arange(4.0, 9.5, 1.0)
GABOR_SIGMA = 0.2  # s; Gaussian width -> frequency resolution about 1/(2*pi*0.2) = 0.8 Hz


def preprocess(ecg, fs):
    """Band-pass 0.5-40 Hz: removes baseline wander (<0.5 Hz) and power-line/muscle noise (>40 Hz)."""
    b, a = signal.butter(2, [0.5, 40], btype="band", fs=fs)
    return signal.filtfilt(b, a, ecg)


def detect_r(x, fs):
    x, _ = nk.ecg_invert(x, sampling_rate=fs, show=False)
    _, info = nk.ecg_peaks(x, sampling_rate=fs, method="neurokit")
    r1 = np.asarray(info["ECG_R_Peaks"], int)
    try:
        _, info2 = nk.ecg_peaks(x, sampling_rate=fs, method="pantompkins1985")
        r2 = np.asarray(info2["ECG_R_Peaks"], int)
    except Exception:
        r2 = np.array([], int)
    return x, r1, r2


def sampen(x, m=2, r=0.2):
    x = np.asarray(x, float)
    n = len(x)
    if n < m + 3:
        return np.nan

    def count(mm):
        emb = np.lib.stride_tricks.sliding_window_view(x, mm)[: n - m]
        d = np.max(np.abs(emb[:, None, :] - emb[None, :, :]), axis=2)
        return (np.sum(d <= r) - len(emb)) / 2

    B, A = count(m), count(m + 1)
    return -np.log(A / B) if A > 0 and B > 0 else np.nan


def rhythm_features(rr):
    f = {}
    f["n_beats"] = len(rr) + 1
    if len(rr) < 5:
        return f
    d = np.diff(rr)
    f["mean_rr"] = rr.mean()
    f["hr"] = 60 / rr.mean()
    f["sdnn"] = rr.std()
    f["rmssd"] = np.sqrt(np.mean(d ** 2))
    f["cv"] = rr.std() / rr.mean()
    f["pnn50"] = np.mean(np.abs(d) > 0.05)
    f["mad_drr_norm"] = np.median(np.abs(d)) / np.median(rr)
    r = 0.2 * rr.std() if rr.std() > 0 else 0.02
    se = sampen(rr, 2, r)
    f["sampen"] = se
    f["cosen"] = se + np.log(2 * r) - np.log(rr.mean()) if np.isfinite(se) else np.nan
    sd1 = np.std(d) / np.sqrt(2)
    sd2 = np.sqrt(max(2 * rr.var() - sd1 ** 2, 1e-12))
    f["sd1"], f["sd2"], f["sd1_sd2"] = sd1, sd2, sd1 / sd2
    tp = np.sum((d[:-1] * d[1:]) < 0)
    f["turning_point_ratio"] = tp / max(len(d) - 1, 1)
    return f


def _beat_matrix(x, r, a, b):
    ok = r[(r - a >= 0) & (r + b < len(x))]
    return ok, np.stack([x[p - a:p + b] for p in ok]) if len(ok) else np.empty((0, a + b))


def atrial_features(x, r, fs, rr):
    """Average-beat subtraction: residual = ECG minus its median heartbeat -> what is left is atrial activity."""
    f = {}
    if len(r) < 6:
        return f, None
    a, b = int(0.25 * fs), int(0.45 * fs)
    ok, M = _beat_matrix(x, r, a, b)
    if len(ok) < 5:
        return f, None
    tmpl = np.median(M, axis=0)
    resid = x.copy()
    for p in ok:
        resid[p - a:p + b] -= tmpl
    qrs_amp = np.ptp(tmpl[a - int(0.05 * fs):a + int(0.05 * fs)]) + 1e-9
    # P-wave region: 250 to 80 ms before the R peak
    pa, pb = 0, a - int(0.08 * fs)
    pt = tmpl[pa:pb] - tmpl[pa:pb].mean()
    pc = [np.corrcoef(m[pa:pb], pt)[0, 1] for m in M if np.std(m[pa:pb]) > 0]
    f["p_corr"] = np.nanmedian(pc) if pc else np.nan
    f["p_amp_rel"] = np.ptp(tmpl[pa:pb]) / qrs_amp
    qc = [np.corrcoef(m, tmpl)[0, 1] for m in M]
    f["qrs_template_corr"] = np.nanmedian(qc)
    fr, P = signal.welch(resid, fs, nperseg=min(len(resid), int(4 * fs)))
    band = lambda lo, hi: P[(fr >= lo) & (fr < hi)].sum()
    f["f_power_ratio"] = band(4, 9) / (band(1, 40) + 1e-12)
    sel = (fr >= 3) & (fr <= 12)
    df = fr[sel][np.argmax(P[sel])]
    f["dominant_freq"] = df
    f["organization_index"] = P[sel & (np.abs(fr - df) <= 0.5)].sum() / (P[sel].sum() + 1e-12)
    f["resid_rel_rms"] = np.std(resid) / qrs_amp
    return f, resid


def gabor_bank(x, fs, freqs=GABOR_FREQS, sigma=GABOR_SIGMA):
    """Complex Gabor filters: Gaussian window (width sigma) times a sinusoid at each centre frequency.
    Returns the envelope |x * g_f| for each frequency (n_freqs, n_samples)."""
    t = np.arange(-3 * sigma, 3 * sigma, 1 / fs)
    env = []
    for f0 in freqs:
        g = np.exp(-t ** 2 / (2 * sigma ** 2)) * np.exp(2j * np.pi * f0 * t)
        g /= np.sum(np.abs(g))
        env.append(np.abs(signal.fftconvolve(x, g, mode="same")))
    return np.array(env)


def gabor_features(x, resid, r, fs):
    """Energy of the 4-9 Hz bank in the T-Q gap (from 350 ms after one beat to 50 ms before the next)."""
    f = {}
    if resid is None or len(r) < 6:
        return f
    env = gabor_bank(resid, fs)
    mask = np.zeros(len(x), bool)
    for p, q in zip(r[:-1], r[1:]):
        s, e = p + int(0.35 * fs), q - int(0.05 * fs)
        if e - s > int(0.1 * fs):
            mask[s:e] = True
    if mask.sum() < fs:
        return f
    qrs_amp = np.median(np.abs(x[r])) + 1e-9
    tq = env[:, mask].mean(axis=1)
    f["gabor_tq_rel"] = tq.max() / qrs_amp
    f["gabor_peak_freq"] = GABOR_FREQS[np.argmax(tq)]
    f["gabor_flatness"] = stats.gmean(tq + 1e-12) / (tq.mean() + 1e-12)
    f["gabor_tq_cv"] = np.std(env[:, mask].max(axis=0)) / (np.mean(env[:, mask].max(axis=0)) + 1e-12)
    return f


def quality_features(raw, x, r1, r2, fs):
    f = {}
    fr, P = signal.welch(raw - raw.mean(), fs, nperseg=min(len(raw), int(4 * fs)))
    tot = P.sum() + 1e-12
    f["hf_power_frac"] = P[fr > 40].sum() / tot
    f["lf_power_frac"] = P[fr < 0.5].sum() / tot
    f["kurtosis"] = stats.kurtosis(x)
    f["flat_frac"] = np.mean(np.abs(np.diff(raw)) < 1e-6)
    if len(r1) and len(r2):
        m = sum(np.min(np.abs(r2 - p)) < 0.05 * fs for p in r1)
        f["bsqi"] = 2 * m / (len(r1) + len(r2))
    else:
        f["bsqi"] = 0.0
    return f


def extract(ecg, fs):
    raw = np.asarray(ecg, float)
    x = preprocess(raw, fs)
    x, r1, r2 = detect_r(x, fs)
    rr = np.diff(r1) / fs
    feats = {"duration_s": len(raw) / fs}
    feats.update(rhythm_features(rr))
    af, resid = atrial_features(x, r1, fs, rr)
    feats.update(af)
    feats.update(gabor_features(x, resid, r1, fs))
    feats.update(quality_features(raw, x, r1, r2, fs))
    return feats


FAMILIES = {
    "rhythm": ["n_beats", "mean_rr", "hr", "sdnn", "rmssd", "cv", "pnn50", "mad_drr_norm", "sampen", "cosen",
               "sd1", "sd2", "sd1_sd2", "turning_point_ratio"],
    "atrial": ["p_corr", "p_amp_rel", "qrs_template_corr", "f_power_ratio", "dominant_freq",
               "organization_index", "resid_rel_rms"],
    "gabor": ["gabor_tq_rel", "gabor_peak_freq", "gabor_flatness", "gabor_tq_cv"],
    "quality": ["duration_s", "hf_power_frac", "lf_power_frac", "kurtosis", "flat_frac", "bsqi"],
}
