"""Build 4c_gradient_boosting_by_hand.ipynb: gradient boosting calculated by hand, then checked against scikit-learn."""
from nb_tools import build

cells = []
md = lambda s: cells.append(("md", s))
code = lambda s: cells.append(("code", s))

md(r"""
# Gradient boosting by hand

This notebook answers the questions on study guide Section 7.1: what $F_0$ is, how the residual $y_i - p_i$ is calculated, what the "current probability" is, what "adding a tree" means, what $h_m(x)$, $F_m(x)$ and $p(x)$ look like. It does the calculation by hand on six recordings, then shows that scikit-learn, the library of the preliminary test, gives exactly the same numbers. The last part opens the real model of the test.

**Time:** about 1 hour.
""")

code(r"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier

AF = Path("../..").resolve()
sys.path.insert(0, str(AF / "feasibility"))
import af_features as Fe

plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.precision", 4)

def sigmoid(F):            # log-odds -> probability
    return 1 / (1 + np.exp(-F))

def logit(p):              # probability -> log-odds
    return np.log(p / (1 - p))
""")

md(r"""
## Part 1. Two ways to write the same number: probability and log-odds

The model works with a **score** $F$, in **log-odds**, not with the probability $p$ directly. They are two ways to write the same thing:

$$F = \ln\frac{p}{1-p} \qquad\Longleftrightarrow\qquad p = \frac{1}{1 + e^{-F}}.$$

- $p$ is between 0 and 1. $\frac{p}{1-p}$ are the **odds** (for example $p = 0.2$ gives odds 0.25, "1 to 4"). $F$ is the natural logarithm of the odds.
- $F$ can be any number: $F = 0$ is $p = 0.5$; negative $F$ means $p < 0.5$; positive $F$ means $p > 0.5$.
- The second formula, $p = 1/(1 + e^{-F})$, is the **sigmoid** (or logistic) function. In the guide, $p(x)$ is this function applied to the score $F_m(x)$ of a recording with features $x$.

**Why log-odds?** Because then the trees can simply *add* their corrections. Adding +1 to $F$ never pushes $p$ above 1; it only moves $p$ closer to 1. If the trees added to $p$ directly, $p$ could become 1.3, which is not a probability.
""")

code(r"""
p = np.array([0.01, 0.09, 0.25, 0.5, 0.75, 0.91, 0.99])
pd.DataFrame({"probability p": p, "odds p/(1-p)": p / (1 - p), "log-odds F": logit(p), "back: sigmoid(F)": sigmoid(logit(p))})
""")

md(r"""
## Part 2. Six recordings, one feature

Six training recordings, with one feature each: MAD-ΔRR (the median beat-to-beat change; high means irregular). The label $y$ is 1 for AF and 0 for not-AF. Recording 6 is the hard case: irregular, but not AF (for example normal rhythm with ectopic beats).

The learning rate here is $\eta = 0.5$, so that each step is easy to see. The real model uses $\eta = 0.05$: smaller steps, and many more trees.
""")

code(r"""
x = np.array([0.02, 0.03, 0.05, 0.08, 0.12, 0.15])     # MAD-ΔRR of six recordings
y = np.array([0, 0, 0, 1, 1, 0])                        # 1 = AF
eta = 0.5
pd.DataFrame({"x (MAD-ΔRR)": x, "y (1 = AF)": y}, index=[f"rec {i}" for i in range(1, 7)])
""")

md(r"""
### Step 0. The first guess, $F_0$

Before any tree, the model knows nothing about the features. Its best single guess, the same for every recording, is **the share of AF in the training data**. Here 2 of 6 recordings are AF, so $\bar p = 1/3$, and in log-odds

$$F_0 = \ln\frac{\bar p}{1 - \bar p} = \ln\frac{1/3}{2/3} = \ln 0.5 = -0.693.$$

**Why the share?** Training minimises the **log-loss**, $L = -\sum_i \left[y_i \ln p_i + (1 - y_i) \ln (1 - p_i)\right]$, which is large when the model gives a low probability to what really happened. Among all constant guesses $p$, the log-loss is smallest at $p = \bar p$. The plot checks this: try every constant $p$ and see where the loss is lowest.
""")

code(r"""
grid = np.linspace(0.01, 0.99, 197)
loss = [-np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)) for q in grid]
best = grid[np.argmin(loss)]
plt.figure(figsize=(6, 3))
plt.plot(grid, loss); plt.axvline(y.mean(), color="r", ls="--", label=f"share of AF = {y.mean():.3f}")
plt.xlabel("constant guess p (the same for all six)"); plt.ylabel("log-loss"); plt.legend()
plt.title(f"lowest loss at p = {best:.3f}", loc="left", fontsize=10); plt.show()

F0 = logit(y.mean())
print(f"F0 = ln({y.mean():.3f} / {1 - y.mean():.3f}) = {F0:.4f} log-odds  ->  p0 = sigmoid(F0) = {sigmoid(F0):.4f}")
""")

md(r"""
### Step 1. The current probability and the residual

The **current probability** $p_i$ of recording $i$ is what the model *so far* says: the sigmoid of its current score, $p_i = \text{sigmoid}(F_{m-1}(x_i))$. So it is a probability, not a log-odds; it is the log-odds converted back. At the start, every recording has $p_i = \text{sigmoid}(F_0) = 1/3$.

The **residual** is the error, in probability units: $r_i = y_i - p_i$.

- An AF recording ($y = 1$) with $p = 1/3$: $r = 1 - 0.333 = +0.667$. The model is too low; push it up.
- A non-AF recording ($y = 0$) with $p = 1/3$: $r = 0 - 0.333 = -0.333$. The model is too high; push it down.

(Why "gradient": the derivative of the log-loss with respect to the score is $\partial L / \partial F_i = p_i - y_i$. So the residual is minus the gradient: the direction in which the score should move.)

### Step 2. A small tree fitted to the residuals: $h_m(x)$

A **tree** is a function: it takes the features of a recording and returns one number. Here the trees are as small as possible: one question, two leaves (a "stump"). For example

$$h_1(x) = \begin{cases} -1.5 & \text{if MAD-ΔRR} \le 0.065 \\ +1.5 & \text{otherwise.} \end{cases}$$

The tree is built in two parts:

1. **The question.** Try every threshold between two neighbouring values of $x$. For each, put the recordings in a left and a right group. Keep the threshold whose groups are most "pure" in their residuals (large positive residuals on one side, negative on the other). The score for this is the **gain** $\sum_{\text{leaves}} \frac{(\sum r_i)^2}{\sum p_i(1-p_i)}$.
2. **The value in each leaf.** $\text{value} = \dfrac{\sum r_i}{\sum p_i (1 - p_i)}$ over the recordings in the leaf.

**Why divide by $p(1-p)$?** The residual is in probability units, but the tree's output is added to the score in log-odds. Near a probability $p$, a change of the score by $\Delta F$ changes the probability by about $p(1-p)\,\Delta F$ (this is the slope of the sigmoid). So to move the probability by $r$, the score must move by about $r / (p(1-p))$. The leaf value is this conversion, for the whole leaf at once.
""")

code(r"""
def fit_stump(x, r, p):
    h = p * (1 - p)
    rows = []
    for thr in (np.sort(x)[:-1] + np.sort(x)[1:]) / 2:
        L = x <= thr
        vL, vR = r[L].sum() / h[L].sum(), r[~L].sum() / h[~L].sum()
        gain = r[L].sum() ** 2 / h[L].sum() + r[~L].sum() ** 2 / h[~L].sum()
        rows.append({"threshold": thr, "left value": vL, "right value": vR, "gain": gain})
    cand = pd.DataFrame(rows)
    best = cand.loc[cand.gain.idxmax()]
    return cand, best

F = np.full(6, F0)
p = sigmoid(F)
r = y - p
cand, best = fit_stump(x, r, p)
print("Tree 1: every possible question, and its gain")
display(cand)
print(f"Best question: is x <= {best.threshold:.3f}?  left leaf value {best['left value']:.4f}, right leaf value {best['right value']:.4f}")
""")

md(r"""
### Step 3. Adding the tree

"Adding a tree" means: for every recording, look up its leaf, multiply the leaf value by the learning rate $\eta$, and add it to the recording's score:

$$F_1(x) = F_0 + \eta\, h_1(x).$$

Then convert the new score to a probability: $p(x) = \text{sigmoid}(F_1(x))$. The new probabilities give new residuals, and the next tree is fitted to those (Steps 1–3 again).

The cell below does three rounds and shows every number.
""")

code(r"""
F = np.full(6, F0)
history = [F.copy()]
trees = []
for m in range(1, 4):
    p = sigmoid(F)
    r = y - p
    _, best = fit_stump(x, r, p)
    hm = np.where(x <= best.threshold, best["left value"], best["right value"])
    trees.append(best)
    step = pd.DataFrame({"x": x, "y": y, f"p before (current probability)": p, "residual y - p": r,
                         f"h{m}(x) (leaf value)": hm, f"eta * h{m}(x)": eta * hm,
                         f"F{m} = F{m-1} + eta*h{m}": F + eta * hm, f"p after = sigmoid(F{m})": sigmoid(F + eta * hm)},
                        index=[f"rec {i}" for i in range(1, 7)])
    print(f"\n=== Tree {m}: question 'x <= {best.threshold:.3f}?', leaf values {best['left value']:.3f} / {best['right value']:.3f}")
    display(step)
    F = F + eta * hm
    history.append(F.copy())
""")

md(r"""
**Read the tables.** After tree 1, the three recordings with low MAD-ΔRR go down, the three with high MAD-ΔRR go up. But recording 6 (irregular, not AF) went up too: one question cannot separate it. Tree 2 is fitted to the new residuals, where recording 6 now has the largest error, so tree 2 asks a new question ($x \le 0.135$) that puts recording 6 alone. Each tree corrects what the earlier trees got wrong. After three trees, the AF recordings have the highest probabilities.

## Part 3. The same with scikit-learn

The preliminary test uses `HistGradientBoostingClassifier` from scikit-learn. With the same settings (stumps: `max_leaf_nodes=2`; the same $\eta$; no regularisation; leaves may hold one recording), it gives exactly the numbers above. `_baseline_prediction` is its $F_0$; `staged_decision_function` gives the score $F_m$ after each tree.
""")

code(r"""
clf = HistGradientBoostingClassifier(max_iter=3, learning_rate=eta, max_leaf_nodes=2, min_samples_leaf=1,
                                     l2_regularization=0.0, early_stopping=False).fit(x.reshape(-1, 1), y)
print("F0 by hand:", round(F0, 4), "| scikit-learn:", np.round(clf._baseline_prediction.ravel()[0], 4))
for m, Fm in enumerate(clf.staged_decision_function(x.reshape(-1, 1)), start=1):
    print(f"F{m} by hand: {np.round(history[m], 4)}\nF{m} sklearn: {np.round(Fm, 4)}\n")
print("final probabilities, by hand:", np.round(sigmoid(history[-1]), 4))
print("final probabilities, sklearn:", np.round(clf.predict_proba(x.reshape(-1, 1))[:, 1], 4))
""")

md(r"""
## Part 4. What $F_m(x)$ looks like

Each tree $h_m$ is a **step function** of the features: constant inside each leaf, jumping at the thresholds. So the final score

$$F_M(x) = F_0 + \eta\, h_1(x) + \eta\, h_2(x) + \dots + \eta\, h_M(x)$$

is a sum of step functions: a staircase. With many small trees the staircase becomes fine, and $p(x) = \text{sigmoid}(F_M(x))$ looks like a smooth curve. With two or more features, each tree asks questions about several features, and $F_M$ is a staircase over all of them.

The left plot shows $F_m(x)$ of the six-recording model after 1, 2 and 3 trees, on a fine grid of $x$. The right plot shows a model trained on 600 real AF and 600 real normal CinC recordings, with MAD-ΔRR only, $\eta = 0.05$ as in the test, and leaves of at least 20 recordings.
""")

code(r"""
grid = np.linspace(0, 0.2, 400).reshape(-1, 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for m, Fm in enumerate(clf.staged_decision_function(grid), start=1):
    axes[0].step(grid[:, 0], Fm, where="post", label=f"F{m}(x)")
axes[0].axhline(F0, color="0.5", ls=":", label="F0")
axes[0].plot(x, np.where(y == 1, 1.2, -1.8), "k^", ms=8, label="the six recordings (top: AF)")
axes[0].set_xlabel("MAD-ΔRR"); axes[0].set_ylabel("score F (log-odds)"); axes[0].legend(fontsize=8)
axes[0].set_title("six recordings: a staircase", loc="left", fontsize=10)

D = pd.read_csv(AF / "feasibility" / "results" / "cinc2017_features.csv")
sub = pd.concat([D[D.label == "A"].sample(600, random_state=0), D[D.label == "N"].sample(600, random_state=0)])
Xr, yr = sub[["mad_drr_norm"]].values, (sub.label == "A").astype(int).values
real = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=2,
                                      early_stopping=False, random_state=0).fit(Xr, yr)
grid2 = np.linspace(0, 0.4, 600).reshape(-1, 1)
for m, Fm in enumerate(real.staged_decision_function(grid2), start=1):
    if m in (1, 10, 50, 400):
        axes[1].plot(grid2[:, 0], sigmoid(Fm), label=f"after {m} tree" + ("s" if m > 1 else ""))
axes[1].set_xlabel("MAD-ΔRR"); axes[1].set_ylabel("p(AF) = sigmoid(F)"); axes[1].legend(fontsize=8)
axes[1].set_title("1,200 real CinC recordings, MAD-ΔRR only", loc="left", fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
## Part 5. The real model of the preliminary test

The test model is the same method, with four differences:

1. **Four classes** (normal N, AF A, other O, noisy ~), not two. Each round fits **one tree per class**, so each class has its own score $F^{(k)}$. The four scores are turned into four probabilities that add up to 1 with the **softmax**: $p^{(k)} = e^{F^{(k)}} / \sum_j e^{F^{(j)}}$ (with two classes, this is the same as the sigmoid). The residual for class $k$ is $y^{(k)} - p^{(k)}$, where $y^{(k)}$ is 1 if the recording is of class $k$.
2. **Larger trees:** up to 31 leaves each (`max_leaf_nodes=31`), so each tree asks up to 30 questions, about any of the 31 features.
3. **Many small steps:** 400 rounds (`max_iter=400`) with $\eta = 0.05$. That is $4 \times 400 = 1{,}600$ trees.
4. **Balanced classes** (`class_weight="balanced"`): AF is only 9% of CinC, so each AF recording counts about 2.8 times, and each normal one about 0.4 times. Then the weighted share of each class is 25%, so $F_0$ is the same for all four classes, and every recording starts at $p = 0.25$ for each class.

The cell trains it on all 8,528 recordings (about 1 minute) and follows the AF recording A00004 through the 400 rounds.
""")

code(r"""
cols = [c for fam in Fe.FAMILIES.values() for c in fam]
X, yl = D[cols], D.label
model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                       class_weight="balanced", random_state=0).fit(X, yl)
print("classes:", list(model.classes_), "| rounds:", model.n_iter_, "| trees:", model.n_iter_ * len(model.classes_))
print("F0 per class:", np.round(model._baseline_prediction.ravel(), 4),
      "-> p0 =", np.round(np.exp(model._baseline_prediction.ravel()) / np.exp(model._baseline_prediction.ravel()).sum(), 3))

i = D.index[D.rec == "A00004"][0]
stages = np.array([s[0] for s in model.staged_decision_function(X.iloc[[i]])])     # (rounds, classes)
probs = np.exp(stages) / np.exp(stages).sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for k, c in enumerate(model.classes_):
    axes[0].plot(stages[:, k], label=c); axes[1].plot(probs[:, k], label=c)
axes[0].set_title("A00004: score F of each class after m rounds", loc="left", fontsize=10)
axes[1].set_title("A00004: softmax probability of each class", loc="left", fontsize=10)
for ax in axes:
    ax.set_xlabel("round m"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
print("final scores:", {c: round(float(v), 2) for c, v in zip(model.classes_, stages[-1])})
print("final probabilities:", {c: round(float(v), 3) for c, v in zip(model.classes_, probs[-1])})
""")

md(r"""
(This model is trained on all recordings, including A00004, so its probability for A00004 is optimistic. The cross-validated numbers in the plan come from models that did not see the recording; walkthrough, Step 9.)

**What one tree of the real model looks like.** Below are the first questions of the first AF tree. Its first question is about the P-wave size (`p_amp_rel`), its second about the rhythm (`mad_drr_norm`): the two clinical criteria of AF. Each line is a node: a question "feature ≤ threshold?", or a leaf with its value (already multiplied by $\eta$). scikit-learn stores the trees in `model._predictors[round][class]`.
""")

code(r"""
k = list(model.classes_).index("A")
nodes = model._predictors[0][k].nodes
def show(n=0, depth=0, max_depth=3):
    nd = nodes[n]
    pad = "    " * depth
    if nd["is_leaf"]:
        print(f"{pad}leaf: add {nd['value']:+.4f} to the AF score  ({nd['count']} recordings)")
        return
    if depth == max_depth:
        print(f"{pad}… (more questions below)")
        return
    print(f"{pad}is {cols[nd['feature_idx']]} <= {nd['num_threshold']:.4f}?")
    show(nd["left"], depth + 1, max_depth)
    show(nd["right"], depth + 1, max_depth)
show()
print("\nleaves in this tree:", int(nodes["is_leaf"].sum()))
""")

md(r"""
## Your questions, in short

- **What is $F_0$?** The first guess, the same for every recording: the log-odds of the share of AF in the training data. It is the constant with the lowest log-loss (Part 2, Step 0).
- **Why is it calculated from the share?** Because before the first tree the model has no information about the features; the best it can say is "how common is AF".
- **How is $y_i - p_i$ calculated?** $y_i$ is the label (1 for AF, 0 for not-AF). $p_i$ is the current probability. Subtract.
- **What is the current probability? Is it the current log-odds?** It is the probability the model gives recording $i$ after the trees so far: $p_i = \text{sigmoid}(F_{m-1}(x_i))$. The log-odds is $F_{m-1}(x_i)$; the probability is that number converted with the sigmoid. Same information, two scales.
- **What does "adding a tree" mean?** For each recording, find its leaf, take the leaf value, multiply by $\eta$, add it to the score.
- **What is $h_m(x)$, and what does it look like?** The $m$-th tree as a function: features in, one number (log-odds) out. It is a set of yes/no questions; each end point (leaf) holds a value $\sum r / \sum p(1-p)$ of the recordings that end there.
- **What is $p(x)$?** The probability of AF for a recording with features $x$: $\text{sigmoid}(F_m(x))$.
- **What does $F_m$ finally look like?** $F_0$ plus $\eta$ times the sum of all tree outputs: a staircase over the features. In the test: 400 rounds, four classes, a softmax at the end.
""")

build(cells, "4c_gradient_boosting_by_hand.ipynb")
print("ok", len(cells), "cells")
