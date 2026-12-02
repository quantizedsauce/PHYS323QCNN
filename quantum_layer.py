"""
Quantum layer for the bone-fracture QCNN (Qiskit).

Input : quantum_features <id>.npz written by the classical script
        (16 features per image, already scaled to [-pi/2, pi/2])
Model : angle-encode the features onto qubits -> trainable circuit ->
        measure the average Z -> sigmoid(w * <Z> + b) = P(fracture)
Output: P(fracture) as a percentage (>= 50% means "broken", True / 1),
        plus a block of tests that check whether those percentages can be trusted.

Usage:
    python quantum_layer.py --npz "quantum_features 1793589991.npz" --quick
    python quantum_layer.py --npz "quantum_features 1793589991.npz"
    python quantum_layer.py --predict-image xray.png \
        --classical-model classical_layer.keras --model "quantum_model 123.npz"

Install:  pip install qiskit qiskit-aer scikit-learn scipy matplotlib
(qiskit-aer is optional but makes training much faster.)
"""
import argparse
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector

SEED = 123


# ==================================================================
# 1. Quantum circuit
# ==================================================================
def make_estimator():
    """Use the fast Aer estimator if it is installed and works, otherwise
    fall back to Qiskit's built-in (slower, but always available) one."""
    try:
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator
        est = AerEstimator()
        qc = QuantumCircuit(2)
        t = ParameterVector("t", 1)
        qc.ry(t[0], 0)
        qc.cz(0, 1)
        obs = SparsePauliOp.from_list([("ZI", 1.0)])
        est.run([(qc, obs, np.array([[0.3]]))]).result()[0].data.evs
        return est, "qiskit-aer EstimatorV2"
    except Exception:
        return StatevectorEstimator(), "qiskit StatevectorEstimator (slower)"


class QuantumClassifier:
    """
    Circuit layout (N qubits, L layers):

        encode : RY(x_i) on every qubit                      (the 16 CNN features)
        L times: RY(theta) + RZ(theta) on every qubit, then a ring of CZ gates
        final  : RY(theta) on every qubit
        measure: M = average of Z_i over all qubits           (value in [-1, 1])

    Trainable parameters: N * (2L + 1) circuit angles + a classical readout
    (scale w and bias b):   P(fracture) = sigmoid(w * <M> + b)
    The observable is diagonal in the Z basis, so on real hardware it needs only
    one measurement setting (read the bitstrings, average the +/-1 values).
    """

    def __init__(self, n_qubits, n_layers, estimator):
        assert n_qubits >= 3, "ring entanglement needs at least 3 qubits"
        self.n_qubits, self.n_layers, self.estimator = n_qubits, n_layers, estimator
        self.n_theta = n_qubits * (2 * n_layers + 1)

        x = ParameterVector("x", n_qubits)
        theta = ParameterVector("theta", self.n_theta)
        qc = QuantumCircuit(n_qubits)
        for i in range(n_qubits):
            qc.ry(x[i], i)
        k = 0
        for _ in range(n_layers):
            for i in range(n_qubits):
                qc.ry(theta[k], i)
                qc.rz(theta[k + 1], i)
                k += 2
            for i in range(n_qubits):
                qc.cz(i, (i + 1) % n_qubits)
        for i in range(n_qubits):
            qc.ry(theta[k], i)
            k += 1
        self.circuit = qc
        self.x_params, self.t_params = list(x), list(theta)

        # The estimator expects columns in the order of circuit.parameters
        pos = {p: i for i, p in enumerate(qc.parameters)}
        self.n_params = len(qc.parameters)
        self.x_idx = [pos[p] for p in self.x_params]
        self.t_idx = [pos[p] for p in self.t_params]

        # Qiskit labels are little-endian: the rightmost character is qubit 0
        terms = []
        for i in range(n_qubits):
            label = ["I"] * n_qubits
            label[n_qubits - 1 - i] = "Z"
            terms.append(("".join(label), 1.0 / n_qubits))
        self.obs = SparsePauliOp.from_list(terms)

    def expectations(self, X, theta, chunk=512):
        """<M> for every row of X. theta is (n_theta,) or one row per sample."""
        X = np.atleast_2d(X)
        vals = np.empty((len(X), self.n_params))
        vals[:, self.x_idx] = X
        vals[:, self.t_idx] = theta
        out = []
        for s in range(0, len(X), chunk):
            pub = (self.circuit, self.obs, vals[s:s + chunk])
            evs = self.estimator.run([pub]).result()[0].data.evs
            out.append(np.asarray(evs, dtype=float).reshape(-1))
        return np.concatenate(out)

    def exact_expectation(self, x, theta):
        """Independent code path (plain Statevector) used only for testing."""
        binding = dict(zip(self.x_params, x))
        binding.update(zip(self.t_params, theta))
        bound = self.circuit.assign_parameters(binding)
        return float(Statevector(bound).expectation_value(self.obs).real)


def sigmoid(t):
    return 1.0 / (1.0 + np.exp(-np.clip(t, -30, 30)))


def predict_proba(model, params, X):
    """P(fracture) for every row of X. params = [theta..., w, b]."""
    nt = model.n_theta
    z = model.expectations(X, params[:nt])
    return sigmoid(params[nt] * z + params[nt + 1])


# ==================================================================
# 2. Training (SPSA gradient estimate + Adam)
# ==================================================================
def weighted_bce(z, y, w, b, cw):
    p = np.clip(sigmoid(w * z + b), 1e-7, 1 - 1e-7)
    return np.mean(cw[y] * -(y * np.log(p) + (1 - y) * np.log(1 - p)))


def readout_grad(z, y, w, b, cw):
    """Exact gradient of the loss with respect to the readout (w, b)."""
    r = cw[y] * (sigmoid(w * z + b) - y)
    return np.mean(r * z), np.mean(r)


class Adam:
    def __init__(self, n, b1=0.9, b2=0.999, eps=1e-8):
        self.m, self.v, self.t = np.zeros(n), np.zeros(n), 0
        self.b1, self.b2, self.eps = b1, b2, eps

    def step(self, params, grad, lr):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return params - lr * mh / (np.sqrt(vh) + self.eps)


def train(model, X, y, cw, iters, batch, lr, rng, X_mon, y_mon, log_every=25):
    """
    Exact gradients would need 2 circuit runs per parameter per image.
    SPSA needs 2 circuit runs per image *in total*: it nudges all angles at once
    in a random +/- direction and uses the change in loss as the gradient estimate.
    This is also the optimizer that copes best with shot noise on real hardware.
    """
    nt = model.n_theta
    params = np.concatenate([rng.normal(0, 0.3, nt), [2.0, 0.0]])   # [theta, w, b]
    opt = Adam(len(params))
    best, best_loss = params.copy(), np.inf
    hist = {"it": [], "train_loss": [], "mon_loss": [], "mon_acc": []}
    recent = []
    t0 = time.time()

    for k in range(iters):
        idx = rng.integers(0, len(X), batch)
        xb, yb = X[idx], y[idx]
        delta = rng.choice([-1.0, 1.0], nt)
        c = 0.2 / (k + 1) ** 0.1
        th, w, b = params[:nt], params[nt], params[nt + 1]

        # one estimator call evaluates the "+" and "-" circuits for the whole batch
        thetas = np.vstack([np.tile(th + c * delta, (batch, 1)),
                            np.tile(th - c * delta, (batch, 1))])
        z = model.expectations(np.concatenate([xb, xb]), thetas)
        zp, zm = z[:batch], z[batch:]
        Lp, Lm = weighted_bce(zp, yb, w, b, cw), weighted_bce(zm, yb, w, b, cw)

        g = np.zeros_like(params)
        g[:nt] = (Lp - Lm) / (2 * c) * delta
        gwp, gbp = readout_grad(zp, yb, w, b, cw)
        gwm, gbm = readout_grad(zm, yb, w, b, cw)
        g[nt], g[nt + 1] = (gwp + gwm) / 2, (gbp + gbm) / 2

        lr_k = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * k / iters)))
        params = opt.step(params, g, lr_k)
        recent.append((Lp + Lm) / 2)

        if (k + 1) % log_every == 0 or k == iters - 1:
            p = predict_proba(model, params, X_mon)
            ml = weighted_bce_from_p(p, y_mon, cw)
            ma = np.mean((p >= 0.5) == y_mon)
            hist["it"].append(k + 1)
            hist["train_loss"].append(float(np.mean(recent)))
            hist["mon_loss"].append(float(ml))
            hist["mon_acc"].append(float(ma))
            recent = []
            if ml < best_loss:
                best_loss, best = ml, params.copy()
            print(f"  iter {k + 1:4d}/{iters}  train loss {hist['train_loss'][-1]:.4f}  "
                  f"monitor loss {ml:.4f}  monitor acc {ma:.3f}  ({time.time() - t0:.0f}s)")
    return best, hist


def weighted_bce_from_p(p, y, cw):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.mean(cw[y] * -(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ==================================================================
# 3. Verification tests
# ==================================================================
def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return bool(ok)


def run_circuit_tests(model, rng):
    """Does the circuit do what we think it does? (no data needed)"""
    print("\n--- Circuit tests ---")
    n = model.n_qubits
    ok = []
    ok.append(check("qubit count", model.circuit.num_qubits == n))
    ok.append(check("trainable angle count", len(model.t_params) == n * (2 * model.n_layers + 1)))

    x = rng.uniform(-np.pi / 2, np.pi / 2, (4, n))
    z0 = model.expectations(x, np.zeros(model.n_theta))
    ok.append(check("zero weights -> <M> equals mean(cos x) (analytic answer)",
                    np.allclose(z0, np.cos(x).mean(axis=1), atol=1e-6)))

    th = rng.uniform(-np.pi, np.pi, model.n_theta)
    z = model.expectations(x, th)
    z_sv = np.array([model.exact_expectation(xi, th) for xi in x[:2]])
    ok.append(check("estimator agrees with plain Statevector simulation",
                    np.allclose(z[:2], z_sv, atol=1e-6)))
    ok.append(check("same input twice gives same output",
                    np.allclose(z, model.expectations(x, th), atol=1e-9)))
    ok.append(check("<M> stays inside [-1, 1]", np.all(np.abs(z) <= 1 + 1e-9)))
    ok.append(check("changing the weights changes the output", not np.allclose(z, z0, atol=1e-3)))
    return all(ok)


def basic_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "acc": (tp + tn) / len(y), "sens": sens, "spec": spec,
        "bal_acc": (sens + spec) / 2, "prec": tp / max(tp + fp, 1),
        "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan"),
        "logloss": float(np.mean(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)))),
        "brier": float(np.mean((p - y) ** 2)),
        "cm": (tn, fp, fn, tp),
    }


def bootstrap_ci(fn, y, p, rng, n=1000):
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def calibration(y, p, sw, bins=10):
    """Do 'x% confident' predictions turn out right x% of the time?
    sw = per-image class weights, so the check uses the same (class-balanced)
    prior the model was trained with."""
    ids = np.clip((p * bins).astype(int), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        m = ids == b
        if m.sum() == 0:
            continue
        pred_mean = np.average(p[m], weights=sw[m])
        true_rate = np.average(y[m], weights=sw[m])
        ece += (sw[m].sum() / sw.sum()) * abs(pred_mean - true_rate)
        rows.append((b / bins, (b + 1) / bins, int(m.sum()), pred_mean, true_rate))
    return rows, ece


def print_report(title, y, p, rng):
    m = basic_metrics(y, p)
    tn, fp, fn, tp = m["cm"]
    acc_lo, acc_hi = bootstrap_ci(lambda a, b: np.mean((b >= 0.5) == a), y, p, rng)
    auc_lo, auc_hi = bootstrap_ci(roc_auc_score, y, p, rng)
    print(f"\n--- {title} ({len(y)} images) ---")
    print(f"  accuracy          {m['acc']:.3f}   95% CI [{acc_lo:.3f}, {acc_hi:.3f}]")
    print(f"  AUC               {m['auc']:.3f}   95% CI [{auc_lo:.3f}, {auc_hi:.3f}]")
    print(f"  sensitivity       {m['sens']:.3f}   (fractures that were caught)")
    print(f"  specificity       {m['spec']:.3f}   (healthy bones correctly cleared)")
    print(f"  precision         {m['prec']:.3f}   balanced accuracy {m['bal_acc']:.3f}")
    print(f"  log loss {m['logloss']:.3f}   Brier {m['brier']:.3f}")
    print(f"  confusion matrix  TN={tn} FP={fp} | FN={fn} TP={tp}")
    return m, (acc_lo, acc_hi), (auc_lo, auc_hi)


# ==================================================================
# 4. Inference helpers (single image / single feature vector)
# ==================================================================
def load_quantum_model(path):
    d = np.load(path, allow_pickle=False)
    est, _ = make_estimator()
    model = QuantumClassifier(int(d["n_qubits"]), int(d["n_layers"]), est)
    return model, d["params"], d["live_cols"]


def predict_features(features16, model, params, live_cols):
    """features16: the 16 CNN outputs (already times pi/2). Returns a result dict."""
    x = np.asarray(features16, dtype=float).reshape(1, -1)[:, live_cols]
    p = float(predict_proba(model, params, x)[0])
    return {
        "fracture": p >= 0.5,
        "label": int(p >= 0.5),
        "p_fracture_pct": 100 * p,
        "confidence_pct": 100 * max(p, 1 - p),   # confidence in whichever answer was given
    }


def predict_image(image_path, classical_model_path, model_path, size=256):
    import tensorflow as tf
    clf = tf.keras.models.load_model(classical_model_path)
    img = tf.io.decode_image(tf.io.read_file(image_path), channels=1, expand_animations=False)
    img = tf.image.resize(img, (size, size))[None] / 255.0           # same as `preprocess`
    feats = clf(img, training=False).numpy()[0] * (np.pi / 2)        # same as extract_features
    model, params, live_cols = load_quantum_model(model_path)
    return predict_features(feats, model, params, live_cols)


# ==================================================================
# 5. Main
# ==================================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", help="quantum_features <id>.npz from the classical script")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--monitor-n", type=int, default=300)
    ap.add_argument("--max-test", type=int, default=0, help="cap the test set size (0 = use all)")
    ap.add_argument("--quick", action="store_true", help="tiny run to check everything works")
    ap.add_argument("--shuffle-test", action="store_true",
                    help="also retrain on shuffled labels as a 'no real learning' reference")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--predict-image")
    ap.add_argument("--classical-model")
    ap.add_argument("--model", help="quantum_model <id>.npz saved by a training run")
    return ap.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    if args.predict_image:
        r = predict_image(args.predict_image, args.classical_model, args.model)
        print(f"Bone broken: {r['fracture']} (label {r['label']})")
        print(f"P(fracture) = {r['p_fracture_pct']:.1f}%   confidence in this answer = {r['confidence_pct']:.1f}%")
        return
    if not args.npz:
        raise SystemExit("Pass --npz <file> to train, or --predict-image to classify an X-ray.")

    if args.quick:
        args.iters, args.monitor_n, args.max_test = 30, 100, 200

    # ---------------- data ----------------
    d = np.load(args.npz, allow_pickle=False)
    X_tr, y_tr = d["X_train"], d["y_train"].astype(int)
    X_va, y_va = d["X_valid"], d["y_valid"].astype(int)
    bp_va = d["body_part_valid"]

    live = np.where(X_tr.std(axis=0) > 1e-3)[0]
    dead = sorted(set(range(X_tr.shape[1])) - set(live.tolist()))
    print(f"Features: {X_tr.shape[1]} total, dead (dropped, no information): {dead}")
    X_tr, X_va = X_tr[:, live], X_va[:, live]
    n_qubits = len(live)

    cw = len(y_tr) / (2 * np.bincount(y_tr, minlength=2))     # class weights, indexed by label
    print(f"Train {len(y_tr)} images ({y_tr.mean():.1%} fracture) | class weights {np.round(cw, 3)}")

    # Half of the validation set steers training (monitor), the other half is
    # only touched once at the end (test).
    i_mon, i_test = train_test_split(np.arange(len(y_va)), test_size=0.5,
                                     stratify=y_va, random_state=args.seed)
    i_mon = i_mon[:args.monitor_n]
    if args.max_test:
        i_test = i_test[:args.max_test]
    X_mon, y_mon = X_va[i_mon], y_va[i_mon]
    X_te, y_te, bp_te = X_va[i_test], y_va[i_test], bp_va[i_test]

    # ---------------- model + circuit tests ----------------
    est, est_name = make_estimator()
    print(f"Simulator: {est_name}")
    model = QuantumClassifier(n_qubits, args.layers, est)
    print(f"Circuit: {n_qubits} qubits, depth {model.circuit.depth()}, "
          f"{model.n_theta} trainable angles + 2 readout parameters")
    tests_ok = run_circuit_tests(model, rng)

    # ---------------- training ----------------
    print(f"\n--- Training ({args.iters} SPSA iterations, batch {args.batch}) ---")
    params, hist = train(model, X_tr, y_tr, cw, args.iters, args.batch, args.lr,
                         rng, X_mon, y_mon)
    run_id = int(time.time())
    np.savez(f"quantum_model {run_id}.npz", params=params, live_cols=live,
             n_qubits=n_qubits, n_layers=args.layers)
    print(f"Saved quantum_model {run_id}.npz")

    # ---------------- evaluation ----------------
    j = rng.choice(len(y_tr), size=min(500 if not args.quick else 100, len(y_tr)), replace=False)
    print("\nEvaluating (this runs the circuit once per image)...")
    p_tr = predict_proba(model, params, X_tr[j])
    p_te = predict_proba(model, params, X_te)

    m_tr = basic_metrics(y_tr[j], p_tr)
    m_te, acc_ci, auc_ci = print_report("HELD-OUT TEST (quantum)", y_te, p_te, rng)
    print(f"\n  train-subset accuracy {m_tr['acc']:.3f} vs test {m_te['acc']:.3f} "
          f"(a big gap means overfitting)")

    # Baselines on exactly the same features
    maj = max(y_te.mean(), 1 - y_te.mean())
    lr_clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X_tr, y_tr)
    p_lr = lr_clf.predict_proba(X_te)[:, 1]
    m_lr = basic_metrics(y_te, p_lr)
    print("\n--- Baselines on the same features ---")
    print(f"  always guess the bigger class: accuracy {maj:.3f}")
    print(f"  classical logistic regression: accuracy {m_lr['acc']:.3f}, AUC {m_lr['auc']:.3f}")
    print(f"  quantum circuit:               accuracy {m_te['acc']:.3f}, AUC {m_te['auc']:.3f}")
    right_q, right_c = (p_te >= 0.5) == y_te, (p_lr >= 0.5) == y_te
    only_q, only_c = int(np.sum(right_q & ~right_c)), int(np.sum(~right_q & right_c))
    pv = binomtest(only_q, only_q + only_c, 0.5).pvalue if only_q + only_c else 1.0
    print(f"  McNemar test quantum vs logistic: quantum-only right {only_q}, "
          f"logistic-only right {only_c}, p = {pv:.3f}")

    # Calibration: do the percentages mean what they say?
    rows, ece = calibration(y_te, p_te, cw[y_te])
    print("\n--- Calibration (are the confidence percentages honest?) ---")
    print("  (class-balanced, matching the class weights used in training)")
    print("  P(fracture) bin   n    mean predicted   actual fracture rate")
    for lo, hi, n, pm, tr in rows:
        print(f"  {lo:.1f}-{hi:.1f}      {n:6d}      {pm:6.1%}          {tr:6.1%}")
    print(f"  expected calibration error (ECE): {ece:.3f}")
    print("\n  Accuracy when only trusting confident predictions:")
    conf = np.maximum(p_te, 1 - p_te)
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        m = conf >= t
        if m.sum():
            print(f"    confidence >= {t:.0%}: {m.mean():6.1%} of images, "
                  f"accuracy {np.mean((p_te[m] >= 0.5) == y_te[m]):.3f}")

    # Confounder check
    print("\n--- Per body part (test) ---")
    for bp in np.unique(bp_te):
        m = bp_te == bp
        auc = roc_auc_score(y_te[m], p_te[m]) if len(np.unique(y_te[m])) == 2 else float("nan")
        print(f"  {bp:>10}: accuracy {np.mean((p_te[m] >= 0.5) == y_te[m]):.3f}, "
              f"AUC {auc:.3f} ({m.sum()} images)")

    # Optional: label-shuffle sanity test
    shuffle_ok = None
    if args.shuffle_test:
        print("\n--- Label-shuffle test (retraining on random labels) ---")
        y_perm = rng.permutation(y_tr)
        p_shuf, _ = train(model, X_tr, y_perm, cw, max(args.iters // 2, 20), args.batch,
                          args.lr, rng, X_mon, y_mon, log_every=50)
        k = min(len(y_te), 500)
        auc_s = roc_auc_score(y_te[:k], predict_proba(model, p_shuf, X_te[:k]))
        bar = 0.5 + abs(auc_s - 0.5)
        shuffle_ok = m_te["auc"] > bar
        check("real model beats the shuffled-label model (what a circuit with no "
              "real learning scores)", shuffle_ok,
              f"real AUC {m_te['auc']:.3f} vs shuffled {auc_s:.3f}")

    # ---------------- verdict ----------------
    print("\n--- Verification summary ---")
    results = [
        check("circuit tests all passed", tests_ok),
        check("beats always-guess-the-bigger-class", m_te["acc"] > maj,
              f"{m_te['acc']:.3f} vs {maj:.3f}"),
        check("AUC better than chance (95% CI lower bound > 0.5)", auc_ci[0] > 0.5,
              f"lower bound {auc_ci[0]:.3f}"),
        check("confidence percentages reasonably calibrated (ECE < 0.10)", ece < 0.10,
              f"ECE {ece:.3f}"),
        check("no heavy overfitting (train - test accuracy < 0.08)",
              m_tr["acc"] - m_te["acc"] < 0.08),
    ]
    if shuffle_ok is not None:
        results.append(shuffle_ok)
    print(f"  {sum(results)} of {len(results)} checks passed")

    # ---------------- plots ----------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(hist["it"], hist["train_loss"], label="train loss (running)")
    ax[0].plot(hist["it"], hist["mon_loss"], label="monitor loss")
    ax[0].set_xlabel("SPSA iteration")
    ax[0].set_ylabel("weighted log loss")
    ax[0].legend()
    fpr, tpr, _ = roc_curve(y_te, p_te)
    ax[1].plot(fpr, tpr, label=f"quantum (AUC {m_te['auc']:.2f})")
    f2, t2, _ = roc_curve(y_te, p_lr)
    ax[1].plot(f2, t2, label=f"logistic reg. (AUC {m_lr['auc']:.2f})")
    ax[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax[1].set_xlabel("false positive rate")
    ax[1].set_ylabel("true positive rate")
    ax[1].legend()
    ax[2].plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax[2].plot([r[3] for r in rows], [r[4] for r in rows], "o-")
    ax[2].set_xlabel("predicted P(fracture)")
    ax[2].set_ylabel("actual fracture rate")
    ax[2].set_title("calibration")
    plt.tight_layout()
    plt.savefig(f"quantum_results {run_id}.png", dpi=150)
    print(f"Saved quantum_results {run_id}.png")

    # ---------------- example outputs ----------------
    print("\n--- Example predictions (first 5 test images) ---")
    for i in range(min(5, len(y_te))):
        p = p_te[i]
        print(f"  true={bool(y_te[i])!s:5}  predicted={bool(p >= 0.5)!s:5}  "
              f"P(fracture)={100 * p:5.1f}%  confidence={100 * max(p, 1 - p):5.1f}%")

    plt.show()


if __name__ == "__main__":
    main()
