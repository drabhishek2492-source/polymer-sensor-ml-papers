"""# Section 0 - Setup, folders and checkpoint helpers
Run this cell first. Everything the notebook produces is written to `ROOT`. Every later section checks for a
`.done` marker, so if Colab disconnects, simply run all cells again and finished sections are skipped.
Set `USE_DRIVE = True` to keep the results in Google Drive."""
import os, sys, json, time, math, random, warnings, pickle, zipfile
warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd
import matplotlib
if "google.colab" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

USE_DRIVE = bool(int(os.environ.get("USE_DRIVE", "0")))   # the notebook config cell sets this
ROOT = os.environ.get("P3_ROOT", "paper3_results")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/paper3_results"
for d in ["data", "models", "tables", "figures", "logs"]:
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)

SEEDS = [0, 1, 2]
FAST = bool(int(os.environ.get("P3_FAST", "0")))   # 1 = smoke test with tiny sizes
T0 = time.time()

def stage_done(name): return os.path.exists(f"{ROOT}/logs/{name}.done")
def mark_done(name, info=None):
    with open(f"{ROOT}/logs/{name}.done", "w") as f:
        json.dump({"stage": name, "minutes": round((time.time()-T0)/60, 2), "info": info or {}}, f)
    print(f"[checkpoint] {name} saved ({(time.time()-T0)/60:.1f} min since start)")
def save_json(obj, name):
    with open(f"{ROOT}/tables/{name}.json", "w") as f: json.dump(obj, f, indent=1, default=float)
def load_json(name):
    with open(f"{ROOT}/tables/{name}.json") as f: return json.load(f)
def save_table(df, name):
    df.to_csv(f"{ROOT}/tables/{name}.csv", index=False); return df
def load_table(name): return pd.read_csv(f"{ROOT}/tables/{name}.csv")


# ---------- progress, status and pause helpers ----------
def log(msg): print(f"[{(time.time()-T0)/60:6.1f} min] {msg}", flush=True)
def bar(i, n, label="", width=24):
    """Text progress bar: bar(2, 3, 'seed')  ->  [################--------] 2/3 seed"""
    f = int(width * i / max(n, 1)); print(f"  [{'#'*f}{'-'*(width-f)}] {i}/{n} {label}", flush=True)
STAGES = {'s00': 'setup', 's01': 'simulator and data', 's02': 'baselines', 's03': 'deep models (longest)', 's04': 'uncertainty', 's05': 'figures', 's06': 'public UCI data set (optional)'}
def status():
    """Shows which sections are finished. Run it any time (also while paused) to see where the notebook stands."""
    print("SECTION STATUS  (results folder:", os.path.abspath(ROOT), ")")
    for k, v in STAGES.items(): print(f"  [{'DONE' if stage_done(k) else ' -- '}] {k}  {v}")
def reset(*names):
    """Forget a finished section so it re-runs next time, e.g.  reset('s03')  (its saved tables stay until overwritten)."""
    for n in names:
        fn = f"{ROOT}/logs/{n}.done"
        if os.path.exists(fn): os.remove(fn); print("reset", n)
def cached_seed(tag, sd, fn):
    """Per-seed checkpoint: if tables/<tag>_seed<sd>.csv exists it is loaded (resume), otherwise fn() runs and its rows are saved."""
    p = f"{ROOT}/tables/{tag}_seed{sd}.csv"
    if os.path.exists(p): log(f"{tag} seed {sd}: loaded from checkpoint"); return pd.read_csv(p).to_dict("records")
    rows = fn(); pd.DataFrame(rows).to_csv(p, index=False); log(f"{tag} seed {sd}: finished and saved"); return rows

# one consistent, colour-blind-safe palette (Okabe-Ito) and compact figure style
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .5,
    "axes.prop_cycle": matplotlib.cycler(color=PAL)})
COL_W, FULL_W = 3.45, 7.1      # inches: one journal column / full text width
def savefig(fig, name):
    fig.savefig(f"{ROOT}/figures/{name}.png", bbox_inches="tight")
    fig.savefig(f"{ROOT}/figures/{name}.pdf", bbox_inches="tight")
    if "google.colab" in sys.modules: plt.show()
    plt.close(fig)
status()
print("Ready. Results folder:", os.path.abspath(ROOT), "| FAST mode:", FAST)
"""# Section 1 - Flexible polymer sensor-array simulator and dataset
A six-channel conducting-polymer chemiresistor array on a flexible substrate is simulated for eight months.
Each channel responds to four gases (NH3, NO2, ethanol, acetone) and to clean air, and is disturbed by temperature,
relative humidity and bending strain (cross-sensitivity, including interaction with the gas response) and by
slow ageing (baseline drift plus loss of sensitivity). Three auxiliary sensors (T, RH, strain) give a second modality.
The data are saved to disk as soon as they are created."""
GASES = ["NH3", "NO2", "EtOH", "Acetone", "Air"]
N_CH = 6
DAYS = 240.0

_mat = np.random.default_rng(1234)                    # fixed "material" properties shared by every device
A_SENS = _mat.uniform(0.25, 0.9, (4, N_CH)) * _mat.choice([-1, 1], (4, N_CH), p=[.35, .65])
B_EXP  = _mat.uniform(0.45, 0.9, (4, N_CH))
ALPHA  = _mat.normal(0.010, 0.004, N_CH)              # log-resistance change per deg C
BETA1  = _mat.normal(0.10, 0.06, N_CH)                # humidity (linear) per 50 %RH
BETA2  = _mat.normal(0.06, 0.04, N_CH)                # humidity (quadratic)
KAPPA  = _mat.normal(6.0, 2.0, N_CH)                  # strain gauge factor (log R per unit strain)
ETA    = _mat.normal(0.25, 0.12, N_CH)                # humidity changes gas sensitivity
ZETA   = _mat.normal(0.35, 0.15, N_CH)                # strain changes gas sensitivity
THETA  = _mat.normal(0.10, 0.05, N_CH)                # temperature changes gas sensitivity
FEAT_NAMES = [f"logR{i+1}" for i in range(N_CH)] + [f"rate{i+1}" for i in range(N_CH)]
AUX_NAMES = ["T", "RH", "strain", "age"]

def _smooth_walk(rng, n_ch, scale):
    knots = np.arange(0, DAYS + 30, 30.0)
    w = np.cumsum(rng.normal(0, scale, (len(knots), n_ch)), axis=0)
    return lambda t: np.stack([np.interp(t, knots, w[:, i]) for i in range(n_ch)], axis=1)

def gen_dataset(seed, n_dev=5, n_per_dev=2000, cs=1.0, drift=1.0, noise=0.015):
    """cs = strength of cross-sensitivity (1.0 = default); drift = ageing strength (1.0 = default)."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ["X", "AUX", "y", "c", "dev", "day"]}
    for d in range(n_dev):
        gain = rng.lognormal(0, 0.08, N_CH)           # device-to-device sensitivity spread
        lam = rng.normal(0.0, 0.12, N_CH) * drift; tau = rng.uniform(40, 120, N_CH)
        rho = rng.normal(0.10, 0.08, N_CH) * drift;   mu = rng.uniform(0.15, 0.75, N_CH) * drift
        walk = _smooth_walk(rng, N_CH, 0.03 * drift)
        n = n_per_dev
        day = rng.uniform(0, DAYS, n)
        y = rng.integers(0, 5, n)
        c = np.where(y < 4, rng.uniform(0, 2, n), 0.0)               # log10 ppm (1 to 100 ppm), 0 for air
        T = np.clip(25 + 5 * np.sin(2 * np.pi * day / 365 + rng.uniform(0, 6.28)) + rng.normal(0, 4, n), 5, 45)
        RH = np.clip(50 + 12 * np.cos(2 * np.pi * day / 365) + rng.normal(0, 15, n), 10, 95)
        eps = np.where(rng.random(n) < 0.6, rng.uniform(0, 0.005, n), rng.uniform(0.005, 0.03, n))
        s = np.zeros((n, N_CH))
        for g in range(4):
            m = y == g
            s[m] += A_SENS[g] * (10 ** c[m, None] / 10.0) ** B_EXP[g] * 0.5
        mod = (1 + cs * ETA * (RH[:, None] - 45) / 50) * (1 - cs * ZETA * eps[:, None] / 0.03) * \
              (1 + cs * THETA * (T[:, None] - 25) / 10)
        age = day[:, None] / DAYS
        decay = np.exp(-mu * age)
        s_eff = s * mod * gain * decay
        base = lam * (1 - np.exp(-day[:, None] / tau)) + rho * age + walk(day)
        logR = np.log1p(np.clip(s_eff, -0.9, None)) + cs * (ALPHA * (T[:, None] - 25) + BETA1 * (RH[:, None] - 45) / 50 +
               BETA2 * ((RH[:, None] - 45) / 50) ** 2 + KAPPA * eps[:, None]) + base + rng.normal(0, noise, (n, N_CH))
        rate = np.tanh(2.0 * s_eff) * (1 + 0.08 * rng.normal(size=(n, N_CH))) + rng.normal(0, 0.02, (n, N_CH))
        Tm = T + rng.normal(0, 0.3, n); RHm = RH + rng.normal(0, 1.5, n); em = eps + rng.normal(0, 0.0015, n)
        out["X"].append(np.hstack([logR, rate])); out["AUX"].append(np.stack([Tm, RHm, em, day / DAYS], 1))
        out["y"].append(y); out["c"].append(c); out["dev"].append(np.full(n, d)); out["day"].append(day)
    return {k: np.concatenate(v) for k, v in out.items()}

def split_masks(D):
    """Train on days 0-60 of devices 0-3 (source domain). Calibration pool: days 100-120 of devices 0-3.
    Test: days 120-240 of devices 0-3 (drifted) and all days of unseen device 4."""
    d, dev = D["day"], D["dev"]
    return {"train": (d < 60) & (dev < 4), "calib": (d >= 100) & (d < 120) & (dev < 4),
            "test": (d >= 120) & (dev < 4), "unseen": (dev == 4)}

if not stage_done("s01"):
    log("starting section s01 ...")
    n_per = 400 if FAST else 2000
    for sd in SEEDS:
        D = gen_dataset(sd, n_per_dev=n_per)
        np.savez_compressed(f"{ROOT}/data/dataset_seed{sd}.npz", **D)
    D = gen_dataset(0, n_per_dev=n_per)
    M = split_masks(D)
    st = pd.DataFrame([{"split": k, "samples": int(v.sum()),
                        "days": f"{D['day'][v].min():.0f}-{D['day'][v].max():.0f}"} for k, v in M.items()])
    save_table(st, "T0_dataset_splits"); print(st)
    # exploratory figure: cross-sensitivity and drift in the raw signals (all in clean air)
    air = D["y"] == 4
    fig, ax = plt.subplots(1, 4, figsize=(FULL_W, 2.0))
    ch = 0
    ax[0].scatter(D["AUX"][air, 0], D["X"][air, ch], s=3, alpha=.4, c=PAL[0]); ax[0].set(xlabel="Temperature (°C)", ylabel="log R/R0, channel 1", title="(a) Temperature")
    ax[1].scatter(D["AUX"][air, 1], D["X"][air, ch], s=3, alpha=.4, c=PAL[1]); ax[1].set(xlabel="Relative humidity (%)", title="(b) Humidity")
    ax[2].scatter(D["AUX"][air, 2] * 100, D["X"][air, ch], s=3, alpha=.4, c=PAL[2]); ax[2].set(xlabel="Bending strain (%)", title="(c) Strain")
    for dv in range(3):
        m = air & (D["dev"] == dv)
        o = np.argsort(D["day"][m]); ax[3].plot(D["day"][m][o], pd.Series(D["X"][m, ch][o]).rolling(40, min_periods=5).mean(), lw=1.2, label=f"device {dv+1}")
    ax[3].set(xlabel="Day", title="(d) Baseline drift"); ax[3].legend(frameon=False)
    fig.tight_layout(); savefig(fig, "F2_crosssens_drift")
    mark_done("s01", {"samples_per_seed": int(len(D["y"]))})
else:
    print("Section 1 already done - skipped.")
"""# Section 2 - Evaluation protocol and classical baselines
Protocol: models are trained on the first 60 days (source domain). They are then tested in four 30-day windows
(days 120-240) and on an unseen device. Few-shot methods may use k labelled samples per class from the 20 days
before each test window (a scheduled recalibration). The calibration pool is removed from the test windows so
that nothing is tested on data it was trained on. Classical baselines: random forest on signals only, random forest
with auxiliary sensors, linear environmental compensation, drift-component correction and re-centring."""
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
CAL_WIN  = [(100, 120), (130, 150), (160, 180), (190, 210)]
EVAL_WIN = [(120, 150), (150, 180), (180, 210), (210, 240.01)]
K_MAIN, K_MAX = 10, 50
NT = 60 if FAST else 200

def load_seed(sd):
    D = dict(np.load(f"{ROOT}/data/dataset_seed{sd}.npz")); D["M"] = split_masks(D); return D

def calib_pool(D, w, rng):
    """Indices of the calibration pool for window w, ordered so that the first k per class form a nested budget."""
    m = np.where((D["dev"] < 4) & (D["day"] >= CAL_WIN[w][0]) & (D["day"] < CAL_WIN[w][1]))[0]
    rng.shuffle(m); order = []
    for g in range(5):
        order.append(m[D["y"][m] == g][:K_MAX])
    return order                                   # list over classes of index arrays

def calib_idx(order, k): return np.concatenate([o[:k] for o in order])

def eval_masks(D, pools):
    """Return dict window -> boolean mask; calibration pools (first K_MAX per class) are excluded."""
    excl = np.zeros(len(D["y"]), bool)
    for order in pools:
        for o in order: excl[o] = True
    out = {}
    for w, (a, b) in enumerate(EVAL_WIN):
        out[f"W{w+1}"] = (D["dev"] < 4) & (D["day"] >= a) & (D["day"] < b) & ~excl
    out["unseen"] = D["M"]["unseen"] & ~excl
    return out

def score(D, mask, yh, ch):
    y, c = D["y"][mask], D["c"][mask]
    gas = y < 4
    return {"acc": float((yh[mask] == y).mean()),
            "f1": float(f1_score(y, yh[mask], average="macro")),
            "mae": float(np.abs(ch[mask][gas] - c[gas]).mean())}

def record(rows, sd, method, k, D, masks, yh, ch):
    for name, m in masks.items():
        r = score(D, m, yh, ch); r.update(seed=sd, method=method, k=k, window=name); rows.append(r)

def fit_rf(Xtr, ytr, ctr, seed):
    clf = RandomForestClassifier(NT, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    g = ytr < 4
    reg = RandomForestRegressor(NT, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(Xtr[g], ctr[g])
    return clf, reg
def pred_rf(m, X): return m[0].predict(X), m[1].predict(X)

def run_baselines(sd):
    D = load_seed(sd); rng = np.random.default_rng(100 + sd)
    pools = [calib_pool(D, w, rng) for w in range(4)]
    masks_all = eval_masks(D, pools)
    tr = D["M"]["train"]; X, A, y, c = D["X"], D["AUX"], D["y"], D["c"]
    rows = []
    # (a) random forest on the six resistances + six response rates
    m = fit_rf(X[tr], y[tr], c[tr], sd); yh, ch = pred_rf(m, X); record(rows, sd, "RF (signals only)", 0, D, masks_all, yh, ch)
    # (b) random forest with the three auxiliary sensors and the device age as extra inputs
    XA = np.hstack([X, A]); m = fit_rf(XA[tr], y[tr], c[tr], sd); yh, ch = pred_rf(m, XA)
    record(rows, sd, "RF + auxiliary sensors", 0, D, masks_all, yh, ch)
    # (c) linear environmental compensation: ridge model of each log-resistance on T, RH, RH^2, strain (fitted on clean air)
    air = tr & (y == 4)
    def env(Aa): return np.stack([Aa[:, 0], Aa[:, 1], Aa[:, 1] ** 2 / 100, Aa[:, 2] * 100], 1)
    ridge = Ridge(1.0).fit(env(A[air]), X[air, :6])
    Xc = X.copy(); Xc[:, :6] = X[:, :6] - ridge.predict(env(A)) + ridge.predict(env(A[air])).mean(0)
    m = fit_rf(Xc[tr], y[tr], c[tr], sd); yh, ch = pred_rf(m, Xc); record(rows, sd, "RF + linear compensation", 0, D, masks_all, yh, ch)
    # few-shot baselines, one recalibration per window
    for k in ([K_MAIN] if FAST else [K_MAIN]):
        for w in range(4):
            ci = calib_idx(pools[w], k); mk = {f"W{w+1}": masks_all[f"W{w+1}"]}
            # (d) re-centring: shift all signal features by the mean class-wise drift seen in the k samples
            dlt = np.mean([X[ci][y[ci] == g].mean(0) - X[tr][y[tr] == g].mean(0) for g in range(5)], axis=0)
            m0 = fit_rf(X[tr], y[tr], c[tr], sd); Xs = X - dlt; yh, ch = pred_rf(m0, Xs)
            record(rows, sd, "RF + re-centring", k, D, mk, yh, ch)
            # (e) drift-component correction: remove the two main class-wise drift directions from all data
            Dl = np.stack([X[ci][y[ci] == g].mean(0) - X[tr][y[tr] == g].mean(0) for g in range(5)])
            V = np.linalg.svd(Dl - 0, full_matrices=False)[2][:2]; P = np.eye(12) - V.T @ V
            Xp = X @ P; m1 = fit_rf(Xp[tr], y[tr], c[tr], sd); yh, ch = pred_rf(m1, Xp)
            record(rows, sd, "RF + component correction", k, D, mk, yh, ch)
            # (f) retrain the forest with the k labelled samples per class added to the source data
            tri = np.concatenate([np.where(tr)[0], ci]); m2 = fit_rf(X[tri], y[tri], c[tri], sd); yh, ch = pred_rf(m2, X)
            record(rows, sd, "RF + k labelled samples", k, D, mk, yh, ch)
    return rows

if not stage_done("s02"):
    log("starting section s02 ...")
    allrows = []
    for i, sd in enumerate(SEEDS):
        allrows += cached_seed("S2", sd, lambda: run_baselines(sd)); bar(i + 1, len(SEEDS), "seeds done")
    df = pd.DataFrame(allrows); df.to_csv(f"{ROOT}/tables/S2_baselines_raw.csv", index=False)
    print(df[df.window.isin(["W1", "W4"])].groupby(["method", "window"])[["acc", "mae"]].mean().round(3))
    mark_done("s02")
else:
    print("Section 2 already done - skipped.")
"""# Section 3 - Multimodal network, conditional VAE augmentation and few-shot latent alignment
(a) FiLM multimodal network: signal encoder whose hidden units are scaled and shifted by an encoder of the auxiliary
modalities (T, RH, strain); heads give gas class and log-concentration. (b) Conditional VAE trained on source data
and used to create synthetic samples under randomised environmental conditions. (c) Few-shot alignment: a 12x12 linear
adapter, initialised at identity, is fitted on k labelled samples per class from the latest calibration window while the
network stays frozen. Every trained model is saved to disk."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
tf.get_logger().setLevel("ERROR")
class EpochLog(keras.callbacks.Callback):
    """Prints a short progress line every few epochs so that a long training never looks frozen."""
    def __init__(self, label, every=10): super().__init__(); self.label, self.every = label, every
    def on_epoch_end(self, ep, logs=None):
        if (ep + 1) % self.every == 0: log(f"   {self.label}: epoch {ep+1}  loss {logs.get('loss', float('nan')):.3f}")
EP = 6 if FAST else 60
CVAE_EP = 6 if FAST else 80

def build_net(multimodal=True, drop=0.15, seed=0):
    tf.keras.utils.set_random_seed(seed)
    xi = keras.Input((12,)); aux_in = keras.Input((3,))
    h = L.Dense(96, activation="swish")(xi)
    if multimodal:
        a = L.Dense(32, activation="swish")(aux_in)
        g = L.Dense(96)(a); b = L.Dense(96)(a)
        h = L.Add()([h, L.Multiply()([h, g]), b])   # h*(1+g)+b
    else:
        # keep the auxiliary input connected (newer Keras refuses unused inputs) but with a frozen all-zero weight, so it has no effect
        h = L.Add()([h, L.Dense(96, use_bias=False, kernel_initializer="zeros", trainable=False)(aux_in)])
    h = L.Dropout(drop)(h); h = L.Dense(64, activation="swish")(h)
    z = L.Dense(16, name="z")(h)
    cls = L.Dense(5, activation="softmax", name="cls")(L.Dense(32, activation="swish")(z))
    reg = L.Dense(1, name="reg")(L.Dense(32, activation="swish")(z))
    m = keras.Model([xi, aux_in], [cls, reg])
    m.compile("adam", loss=["sparse_categorical_crossentropy", "mse"])
    return m

def fit_net(m, X, A, y, c, epochs=EP, sw=None, verbose=0):
    w = np.where(y < 4, 1.0, 0.0) if sw is None else sw * np.where(y < 4, 1.0, 0.0)
    m.fit([X, A], [y, c], sample_weight=[np.ones(len(y)) if sw is None else sw, w],
          epochs=epochs, batch_size=64, verbose=verbose, callbacks=[EpochLog('network')] if verbose == 0 else [])
    return m

def predict_net(m, X, A, T=1):
    p, r = m.predict([X, A], verbose=0, batch_size=2048)
    return p, r[:, 0]

# ---------- conditional VAE ----------
class CVAE(keras.Model):
    def __init__(self, zd=6):
        super().__init__(); self.zd = zd
        self.enc = keras.Sequential([L.Dense(64, activation="swish"), L.Dense(64, activation="swish"), L.Dense(2 * zd)])
        self.dec = keras.Sequential([L.Dense(64, activation="swish"), L.Dense(64, activation="swish"), L.Dense(12)])
        self.tr = keras.metrics.Mean(name="loss")
    def cond(self, y, c, a):
        return tf.concat([tf.one_hot(tf.cast(y, tf.int32), 5), c[:, None], a], 1)
    def train_step(self, data):
        (x, y, c, a), = [data]
        with tf.GradientTape() as t:
            mu, lv = tf.split(self.enc(tf.concat([x, self.cond(y, c, a)], 1)), 2, 1)
            z = mu + tf.exp(0.5 * lv) * tf.random.normal(tf.shape(mu))
            xr = self.dec(tf.concat([z, self.cond(y, c, a)], 1))
            rec = tf.reduce_mean(tf.reduce_sum((x - xr) ** 2, 1)); kl = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + lv - mu ** 2 - tf.exp(lv), 1))
            loss = rec + 0.5 * kl
        self.optimizer.apply_gradients(zip(t.gradient(loss, self.trainable_variables), self.trainable_variables))
        self.tr.update_state(loss); return {"loss": self.tr.result()}
    def sample(self, y, c, a):
        z = tf.random.normal((len(y), self.zd)); return self.dec(tf.concat([z, self.cond(y, c, a)], 1)).numpy()

def train_cvae(X, A, y, c, seed):
    tf.keras.utils.set_random_seed(seed)
    v = CVAE(); v.compile(keras.optimizers.Adam(2e-3))
    ds = tf.data.Dataset.from_tensor_slices((X.astype("f"), y.astype("f"), c.astype("f"), A.astype("f"))).shuffle(4000).batch(64)
    v.fit(ds, epochs=CVAE_EP, verbose=0); return v

def synth(v, A, y, c, n, rng, aux_scale=1.0):
    """Synthetic samples: class/concentration copied from real data, environment re-drawn over the observed range."""
    i = rng.integers(0, len(y), n); a = A[i].copy()
    a[:, 0] = rng.uniform(A[:, 0].min(), A[:, 0].max(), n); a[:, 1] = rng.uniform(A[:, 1].min(), A[:, 1].max(), n)
    a[:, 2] = rng.uniform(A[:, 2].min(), A[:, 2].max(), n)
    return v.sample(y[i], c[i], a), a, y[i], c[i]

# ---------- few-shot alignment ----------
def align_adapter(m, X, A, y, c, ci, reg_w=1e-2, steps=150 if not FAST else 30, X_src=None, A_src=None, y_src=None, c_src=None):
    """Fit identity-initialised linear adapter W,b on input signals using k labelled samples (frozen network)."""
    W = tf.Variable(np.eye(12, dtype="f")); b = tf.Variable(np.zeros(12, "f"))
    opt = keras.optimizers.Adam(0.01)
    xk, ak, yk, ck = [tf.constant(v[ci].astype("f") if v.dtype.kind == "f" else v[ci]) for v in (X, A, y, c)]
    for _ in range(steps):
        with tf.GradientTape() as t:
            p, r = m([xk @ W + b, ak], training=False)
            ce = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(yk, p))
            mask = tf.cast(yk < 4, tf.float32)
            mse = tf.reduce_sum(mask * (r[:, 0] - ck) ** 2) / (tf.reduce_sum(mask) + 1e-6)
            loss = ce + mse + reg_w * tf.reduce_sum((W - np.eye(12, dtype="f")) ** 2) + reg_w * tf.reduce_sum(b ** 2)
        opt.apply_gradients(zip(t.gradient(loss, [W, b]), [W, b]))
    return W.numpy(), b.numpy()

def apply_adapter(m, X, A, W, b): return predict_net(m, (X @ W + b).astype("f"), A)

def run_deep(sd):
    D = load_seed(sd); rng = np.random.default_rng(200 + sd)
    pools = [calib_pool(D, w, np.random.default_rng(100 + sd)) for w in range(4)]   # identical pools to Section 2
    masks_all = eval_masks(D, pools)
    tr = D["M"]["train"]; X, A, y, c = [D[k].astype("f") if k in ("X", "AUX") else D[k] for k in ("X", "AUX", "y", "c")]
    # standardise with source statistics
    mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-6; ma, sa = A[tr].mean(0), A[tr].std(0) + 1e-6
    Xn = ((X - mx) / sx).astype("f"); An = ((A - ma) / sa).astype("f")[:, :3]   # T, RH, strain only: device age is not used (it would be extrapolated)
    rows = []
    def rec(method, k, mk, p, r):
        yh = p.argmax(1)
        for name, m_ in mk.items():
            sc = score(D, m_, yh, r); sc.update(seed=sd, method=method, k=k, window=name); rows.append(sc)
    # (1) plain MLP without auxiliary modality; (2) multimodal FiLM network
    net0 = fit_net(build_net(False, seed=sd), Xn[tr], An[tr], y[tr], c[tr]); p, r = predict_net(net0, Xn, An); rec("MLP (signals only)", 0, masks_all, p, r)
    net1 = fit_net(build_net(True, seed=sd), Xn[tr], An[tr], y[tr], c[tr]); p, r = predict_net(net1, Xn, An); rec("Multimodal FiLM", 0, masks_all, p, r)
    net1.save(f"{ROOT}/models/film_seed{sd}.keras")
    # (3) multimodal + CVAE augmentation (synthetic = 1x real source)
    v = train_cvae(Xn[tr], An[tr], y[tr], c[tr], sd)
    xs, as_, ys, cs = synth(v, An[tr], y[tr], c[tr], int(tr.sum()), rng)
    netg = fit_net(build_net(True, seed=sd), np.vstack([Xn[tr], xs]), np.vstack([An[tr], as_]),
                   np.concatenate([y[tr], ys]), np.concatenate([c[tr], cs])); p, r = predict_net(netg, Xn, An); rec("Multimodal + CVAE", 0, masks_all, p, r)
    netg.save(f"{ROOT}/models/film_cvae_seed{sd}.keras")
    # quality of synthetic data (real vs synthetic class-mean distance, first seed saved for the figure)
    if sd == 0:
        np.savez_compressed(f"{ROOT}/data/synthetic_seed0.npz", real=Xn[tr], syn=xs, y=y[tr], ys=ys)
    # (4) few-shot alignment on top of the multimodal(+CVAE) network, k sweep
    ks = [5, 10] if FAST else [1, 2, 5, 10, 20, 50]
    for w in range(4):
        mk = {f"W{w+1}": masks_all[f"W{w+1}"]}
        for k in ks:
            ci = calib_idx(pools[w], k)
            for nm, net in (("Multimodal + alignment", net1), ("Multimodal + CVAE + alignment", netg)):
                W, b = align_adapter(net, Xn, An, y, c, ci); p, r = apply_adapter(net, Xn, An, W, b); rec(nm, k, mk, p, r)
            # ablation: alignment without auxiliary modality
            if k == K_MAIN:
                W, b = align_adapter(net0, Xn, An, y, c, ci); p, r = apply_adapter(net0, Xn, An, W, b); rec("MLP + alignment", k, mk, p, r)
                # plain fine-tuning of all weights on the k samples (baseline for alignment)
                nf = keras.models.clone_model(netg); nf.set_weights(netg.get_weights()); nf.compile("adam", loss=["sparse_categorical_crossentropy", "mse"])
                nf.fit([Xn[ci], An[ci]], [y[ci], c[ci]], epochs=30, batch_size=16, verbose=0)
                p, r = predict_net(nf, Xn, An); rec("Multimodal + CVAE + fine-tuning", k, mk, p, r)
    # unseen device: alignment from k samples of that device's first 20 days is not available -> use window-4 pool of devices 0-3 (zero-shot)
    return rows, dict(net1=net1, netg=netg, Xn=Xn, An=An, D=D, tr=tr, mx=mx, sx=sx)

if not stage_done("s03"):
    log("starting section s03 ...")
    allrows = []
    for i, sd in enumerate(SEEDS):
        allrows += cached_seed("S3", sd, lambda: run_deep(sd)[0]); bar(i + 1, len(SEEDS), "seeds done (each seed trains 6 networks)")
        pd.DataFrame(allrows).to_csv(f"{ROOT}/tables/S3_deep_raw.csv", index=False)      # progressive save after each seed
    mark_done("s03")
else:
    print("Section 3 already done - skipped.")
"""# Section 4 - Uncertainty: Monte-Carlo dropout, calibration error and selective prediction
Saved zero-shot models are loaded and run 30 times with dropout switched on. The mean softmax gives the prediction and a
confidence value; expected calibration error (ECE, 10 bins) is compared with a single deterministic pass. Selective
prediction keeps only the most confident fraction of samples and reports accuracy on the kept part."""
def ece(conf, correct, nb=10):
    b = np.minimum((conf * nb).astype(int), nb - 1); e = 0.0
    for i in range(nb):
        m = b == i
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)

def mc_predict(net, Xn, An, n=30):
    ps = np.stack([net([Xn, An], training=True)[0].numpy() for _ in range(n)]); return ps.mean(0)

if not stage_done("s04"):
    log("starting section s04 ...")
    rows, rel, sel = [], [], []
    for sd in SEEDS:
        D = load_seed(sd); pools = [calib_pool(D, w, np.random.default_rng(100 + sd)) for w in range(4)]; mk = eval_masks(D, pools)
        tr = D["M"]["train"]; X, A, y = D["X"].astype("f"), D["AUX"].astype("f"), D["y"]
        Xn = ((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)).astype("f"); An = ((A - A[tr].mean(0)) / (A[tr].std(0) + 1e-6)).astype("f")[:, :3]
        for nm, f in (("Multimodal FiLM", "film"), ("Multimodal + CVAE", "film_cvae")):
            net = keras.models.load_model(f"{ROOT}/models/{f}_seed{sd}.keras", compile=False)
            pd_ = net.predict([Xn, An], verbose=0)[0]; pm = mc_predict(net, Xn, An, 10 if FAST else 30)
            for w in ("W1", "W2", "W3", "W4", "unseen"):
                m = mk[w]
                for tag, p in (("deterministic", pd_), ("MC dropout", pm)):
                    conf = p[m].max(1); cor = (p[m].argmax(1) == y[m]).astype(float)
                    rows.append(dict(seed=sd, model=nm, window=w, mode=tag, acc=cor.mean(), conf=conf.mean(), ece=ece(conf, cor)))
            if sd == 0 and f == "film":
                m = mk["W4"]; p = pm[m]; cor = (p.argmax(1) == y[m]).astype(float); conf = p.max(1)
                for lo in np.linspace(0, .9, 10):
                    s = (conf >= lo) & (conf < lo + .1)
                    if s.sum() > 3: rel.append(dict(lo=lo, conf=conf[s].mean(), acc=cor[s].mean(), n=int(s.sum())))
                o = np.argsort(-conf)
                for fr in np.linspace(.1, 1, 10): k = int(fr * len(o)); sel.append(dict(coverage=fr, acc=cor[o[:k]].mean()))
    save_table(pd.DataFrame(rows), "S4_uncertainty_raw"); save_table(pd.DataFrame(rel), "S4_reliability"); save_table(pd.DataFrame(sel), "S4_selective")
    print(pd.DataFrame(rows).groupby(["model", "mode"])[["acc", "ece"]].mean().round(3))
    mark_done("s04")
else: print("Section 4 already done - skipped.")
"""# Section 5 - Summary tables and figures for Paper 3 (read from saved CSV files)"""
B0 = load_table("S2_baselines_raw"); B1 = load_table("S3_deep_raw"); R = pd.concat([B0, B1], ignore_index=True)
def agg(d, col): g = d.groupby(["method", "k", "window"])[col].agg(["mean", "std"]).reset_index(); return g
if not stage_done("s05"):
    log("starting section s05 ...")
    # Table: zero-shot
    zs = ["RF (signals only)", "RF + auxiliary sensors", "RF + linear compensation", "MLP (signals only)", "Multimodal FiLM", "Multimodal + CVAE"]
    t = R[(R.k == 0) & R.method.isin(zs)].copy(); t["win"] = t.window
    T_zero = t.groupby(["method", "window"])[["acc", "f1", "mae"]].mean().reset_index()
    save_table(T_zero, "T_zero_shot")
    # Table: few-shot at k=10
    fs = ["RF + re-centring", "RF + component correction", "RF + k labelled samples", "MLP + alignment", "Multimodal + alignment", "Multimodal + CVAE + fine-tuning", "Multimodal + CVAE + alignment"]
    t2 = R[(R.k == K_MAIN) & R.method.isin(fs) & R.window.isin(["W1", "W2", "W3", "W4"])]
    T_few = t2.groupby("method")[["acc", "f1", "mae"]].agg(["mean", "std"]); T_few.columns = ["_".join(c) for c in T_few.columns]; save_table(T_few.reset_index(), "T_few_shot_k10")
    print(T_few.round(3))
    # F3: accuracy and MAE across windows
    wins = ["W1", "W2", "W3", "W4"]; fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.5))
    show = [("RF (signals only)", 0), ("RF + linear compensation", 0), ("Multimodal FiLM", 0), ("RF + k labelled samples", K_MAIN), ("Multimodal + CVAE + fine-tuning", K_MAIN), ("Multimodal + CVAE + alignment", K_MAIN)]
    for j, (mth, k) in enumerate(show):
        d = R[(R.method == mth) & (R.k == k) & R.window.isin(wins)].groupby("window")[["acc", "mae"]].agg(["mean", "std"])
        lab = mth + ("" if k == 0 else f" (k={k})"); ls = "--" if k == 0 else "-"
        ax[0].errorbar(range(4), d[("acc", "mean")], d[("acc", "std")], fmt="o" + ls, ms=3, capsize=2, lw=1.1, label=lab, color=PAL[j])
        ax[1].errorbar(range(4), d[("mae", "mean")], d[("mae", "std")], fmt="o" + ls, ms=3, capsize=2, lw=1.1, color=PAL[j])
    for a, yl, t_ in zip(ax, ["Accuracy", "Concentration MAE (log10 ppm)"], ["(a) Gas identification", "(b) Concentration"]):
        a.set_xticks(range(4)); a.set_xticklabels(["120-150", "150-180", "180-210", "210-240"]); a.set(xlabel="Test window (days)", ylabel=yl, title=t_)
    ax[0].legend(frameon=False, fontsize=5.5, loc="lower left"); fig.tight_layout(); savefig(fig, "F3_windows")
    # F4: few-shot budget sweep
    sw = R[R.method.isin(["Multimodal + alignment", "Multimodal + CVAE + alignment"]) & R.window.isin(wins)].groupby(["method", "k"])[["acc", "mae"]].mean().reset_index()
    base = R[(R.method == "Multimodal FiLM") & (R.k == 0) & R.window.isin(wins)][["acc", "mae"]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2))
    for j, mth in enumerate(["Multimodal + alignment", "Multimodal + CVAE + alignment"]):
        d = sw[sw.method == mth]; ax[0].plot(d.k, d.acc, "o-", ms=3, label=mth, color=PAL[j]); ax[1].plot(d.k, d.mae, "o-", ms=3, color=PAL[j])
    ax[0].axhline(base.acc, ls="--", c=PAL[7], lw=.9, label="zero-shot FiLM"); ax[1].axhline(base.mae, ls="--", c=PAL[7], lw=.9)
    for a, yl in zip(ax, ["Accuracy", "MAE (log10 ppm)"]): a.set_xscale("log"); a.set(xlabel="Labelled samples per class (k)", ylabel=yl)
    ax[0].legend(frameon=False, fontsize=6); fig.tight_layout(); savefig(fig, "F4_fewshot")
    # F5: heatmap method x window MAE
    ms = [m for m, k in show]; H = np.array([[R[(R.method == m) & (R.k == k) & (R.window == w)]["mae"].mean() for w in wins + ["unseen"]] for m, k in show])
    fig, ax = plt.subplots(figsize=(COL_W + .9, 2.4)); im = ax.imshow(H, cmap="magma_r", aspect="auto"); ax.grid(False)
    ax.set_xticks(range(5)); ax.set_xticklabels(["W1", "W2", "W3", "W4", "Unseen"]); ax.set_yticks(range(len(show))); ax.set_yticklabels([m + ("" if k == 0 else f" k={k}") for m, k in show], fontsize=5.5)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]): ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if H[i, j] > H.max() * .55 else "black")
    ax.set_title("Concentration MAE (log10 ppm)"); fig.colorbar(im, ax=ax, fraction=.05); fig.tight_layout(); savefig(fig, "F5_heatmap")
    # F6: CVAE synthetic vs real (PCA)
    from sklearn.decomposition import PCA
    S = np.load(f"{ROOT}/data/synthetic_seed0.npz"); pca = PCA(2).fit(S["real"]); r2, s2 = pca.transform(S["real"]), pca.transform(S["syn"])
    fig, ax = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2))
    for a, z, t_ in zip(ax, (r2, s2), ("(a) Real source data", "(b) CVAE synthetic data")):
        for g in range(5): m = (S["y"] if z is r2 else S["ys"]) == g; a.scatter(z[m, 0], z[m, 1], s=3, alpha=.5, c=PAL[g], label=GASES[g])
        a.set(xlabel="PC 1", ylabel="PC 2", title=t_)
    ax[0].legend(frameon=False, fontsize=6, markerscale=2); fig.tight_layout(); savefig(fig, "F6_cvae")
    # F7: uncertainty
    rel = load_table("S4_reliability"); sel = load_table("S4_selective"); fig, ax = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2))
    ax[0].plot([0, 1], [0, 1], "--", c=PAL[7]); ax[0].plot(rel.conf, rel.acc, "o-", ms=3, c=PAL[0]); ax[0].set(xlabel="Confidence", ylabel="Accuracy", title="(a) Reliability, window W4")
    ax[1].plot(sel.coverage, sel.acc, "o-", ms=3, c=PAL[2]); ax[1].set(xlabel="Fraction of samples kept", ylabel="Accuracy", title="(b) Selective prediction")
    fig.tight_layout(); savefig(fig, "F7_uncertainty")
    mark_done("s05")
else: print("Section 5 already done - skipped.")
"""# Section 6 - Validation on a PUBLIC drift data set (UCI Gas Sensor Array Drift Dataset at Different Concentrations)
Data: 13,910 measurements of 16 metal-oxide sensors, 6 gases, 10 batches over 36 months, 128 features, with the gas
concentration given (Vergara et al. 2012; Rodriguez-Lujan et al. 2014; CC BY 4.0). The data set has NO temperature, humidity or
strain readings, so the multimodal (FiLM) part cannot be tested here; this section tests the drift-calibration idea only:
train on batch 1, test on batches 2-10 with no recalibration (zero-shot), and with k labelled samples per class taken from the
PREVIOUS batch (so calibration and test samples never overlap). Methods: random forest, MLP, RF + re-centring,
RF + k samples, MLP + linear alignment (full 128x128 and diagonal), MLP + fine-tuning.
DATA: the cell downloads the zip from UCI. If the download fails (no internet), download the zip by hand from
https://archive.ics.uci.edu/dataset/270 , unzip it, and put batch1.dat ... batch10.dat into the folder  <ROOT>/data/uci/ ."""
import glob, io, urllib.request, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as L
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
UCI_DIR = f"{ROOT}/data/uci"; os.makedirs(UCI_DIR, exist_ok=True)
UCI_URLS = ["https://archive.ics.uci.edu/static/public/270/gas+sensor+array+drift+dataset+at+different+concentrations.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00270/gas_sensor_array_drift_dataset_at_different_concentrations.zip"]
UCI_EP = 5 if FAST else 150

def uci_fetch():
    if len(glob.glob(f"{UCI_DIR}/**/batch*.dat", recursive=True)) >= 10: return
    for u in UCI_URLS:
        try:
            print("downloading", u); z = urllib.request.urlopen(u, timeout=120).read()
            zipfile.ZipFile(io.BytesIO(z)).extractall(UCI_DIR); return
        except Exception as e: print("  failed:", e)
    raise FileNotFoundError(f"Could not download. Put batch1.dat ... batch10.dat into {UCI_DIR}")

def uci_load():
    files = {int(os.path.basename(f)[5:-4]): f for f in glob.glob(f"{UCI_DIR}/**/batch*.dat", recursive=True)}
    X, g, c, b = [], [], [], []
    for bi in sorted(files):
        for line in open(files[bi]):
            t = line.split()
            if not t: continue
            lab, conc = t[0].split(";"); v = np.zeros(128)
            for kv in t[1:]:
                i, x = kv.split(":"); v[int(i) - 1] = float(x)
            X.append(v); g.append(int(float(lab)) - 1); c.append(float(conc)); b.append(bi)
    X = np.array(X); X = np.sign(X) * np.log1p(np.abs(X))            # compress the huge dynamic range
    return X, np.array(g), np.log10(np.maximum(np.array(c), 1e-3)), np.array(b)

class Align(L.Layer):
    """Linear adapter started at the identity; a penalty keeps it close to the identity. mode: 'full' (d x d) or 'diag' (scale+shift)."""
    def __init__(self, d, mode, lam, **kw):
        super().__init__(**kw); self.d, self.mode, self.lam = d, mode, lam
    def build(self, s):
        if self.mode == "full": self.W = self.add_weight(shape=(self.d, self.d), initializer=keras.initializers.Identity(), name="W")
        else: self.W = self.add_weight(shape=(self.d,), initializer="ones", name="W")
        self.b = self.add_weight(shape=(self.d,), initializer="zeros", name="b")
    def call(self, x):
        I = tf.eye(self.d) if self.mode == "full" else tf.ones(self.d)
        self.add_loss(self.lam * (tf.reduce_sum((self.W - I) ** 2) + tf.reduce_sum(self.b ** 2)))
        return (x @ self.W if self.mode == "full" else x * self.W) + self.b

def uci_net(seed):
    tf.keras.utils.set_random_seed(seed)
    xi = keras.Input((128,)); h = L.Dense(128, activation="swish")(xi); h = L.Dropout(.15)(h); h = L.Dense(64, activation="swish")(h)
    cls = L.Dense(6, activation="softmax", name="cls")(h); reg = L.Dense(1, name="reg")(h)
    m = keras.Model(xi, [cls, reg]); m.compile("adam", loss=["sparse_categorical_crossentropy", "mse"]); return m

def uci_align(base, Xc, yc, cc, mode, seed, lam=1e-2, steps=150):
    tf.keras.utils.set_random_seed(seed); base.trainable = False
    xi = keras.Input((128,)); a = Align(128, mode, lam)(xi); out = base(a); m = keras.Model(xi, out)
    m.compile(keras.optimizers.Adam(1e-2 if mode == "diag" else 1e-3), loss=["sparse_categorical_crossentropy", "mse"])
    m.fit(Xc, [yc, cc], epochs=steps, batch_size=len(Xc), verbose=0); return m

def uci_pred(m, X):
    p, r = m.predict(X, verbose=0, batch_size=2048); return p.argmax(1), r[:, 0]

def uci_score(y, c, yh, ch):
    return dict(acc=float((y == yh).mean()), f1=float(f1_score(y, yh, average="macro")), mae=float(np.abs(c - ch).mean()))

def uci_run_seed(sd, X, g, c, b):
    rng = np.random.RandomState(sd); rows = []
    tr = b == 1; sc = StandardScaler().fit(X[tr]); Z = sc.transform(X)
    Ztr, gtr, ctr = Z[tr], g[tr], c[tr]
    rf_c = RandomForestClassifier(300, random_state=sd, n_jobs=-1).fit(Ztr, gtr); rf_r = RandomForestRegressor(300, random_state=sd, n_jobs=-1).fit(Ztr, ctr)
    net = uci_net(sd); net.fit(Ztr, [gtr, ctr], epochs=UCI_EP, batch_size=32, sample_weight=[np.ones(len(gtr)), np.ones(len(gtr))], verbose=0)
    for bt in range(2, 11):
        te = b == bt
        if te.sum() == 0: continue
        Zt, gt, ct = Z[te], g[te], c[te]
        rows.append(dict(seed=sd, method="RF", k=0, batch=bt, **uci_score(gt, ct, rf_c.predict(Zt), rf_r.predict(Zt))))
        rows.append(dict(seed=sd, method="MLP", k=0, batch=bt, **uci_score(gt, ct, *uci_pred(net, Zt))))
        pool = np.where(b == bt - 1)[0]
        for k in ([1, 5, 10, 20] if not FAST else [10]):
            idx = np.concatenate([rng.choice(pool[g[pool] == cl], min(k, (g[pool] == cl).sum()), replace=False) for cl in range(6) if (g[pool] == cl).any()])
            Zc, gc, cc = Z[idx], g[idx], c[idx]
            # RF + re-centring: subtract the mean class-wise shift between the calibration samples and the training data
            sh = np.mean([Zc[gc == cl].mean(0) - Ztr[gtr == cl].mean(0) for cl in np.unique(gc) if (gtr == cl).any()], 0)
            rows.append(dict(seed=sd, method="RF + re-centring", k=k, batch=bt, **uci_score(gt, ct, rf_c.predict(Zt - sh), rf_r.predict(Zt - sh))))
            Za, ga, ca = np.vstack([Ztr, Zc]), np.concatenate([gtr, gc]), np.concatenate([ctr, cc])
            rc = RandomForestClassifier(300, random_state=sd, n_jobs=-1).fit(Za, ga); rr = RandomForestRegressor(300, random_state=sd, n_jobs=-1).fit(Za, ca)
            rows.append(dict(seed=sd, method="RF + k samples", k=k, batch=bt, **uci_score(gt, ct, rc.predict(Zt), rr.predict(Zt))))
            for mode in ("diag", "full"):
                base = keras.models.clone_model(net); base.set_weights(net.get_weights())
                al = uci_align(base, Zc, gc, cc, mode, sd)
                rows.append(dict(seed=sd, method=f"MLP + alignment ({mode})", k=k, batch=bt, **uci_score(gt, ct, *uci_pred(al, Zt))))
            ft = keras.models.clone_model(net); ft.set_weights(net.get_weights()); ft.compile(keras.optimizers.Adam(1e-3), loss=["sparse_categorical_crossentropy", "mse"])
            ft.fit(Zc, [gc, cc], epochs=60, batch_size=len(Zc), verbose=0)
            rows.append(dict(seed=sd, method="MLP + fine-tuning", k=k, batch=bt, **uci_score(gt, ct, *uci_pred(ft, Zt))))
    return pd.DataFrame(rows)

if not stage_done("s06_uci"):
    log("starting section s06_uci ...")
    uci_fetch(); X, g, c, b = uci_load(); print("loaded", X.shape, "batches:", np.unique(b), "classes:", np.unique(g))
    allr = []
    for sd in SEEDS:
        fn = f"{ROOT}/tables/UCI_seed{sd}.csv"
        if os.path.exists(fn): allr.append(pd.read_csv(fn)); continue
        df = uci_run_seed(sd, X, g, c, b); df.to_csv(fn, index=False); allr.append(df); print("seed", sd, "done")
    R = save_table(pd.concat(allr, ignore_index=True), "UCI_raw")
    save_json({"n_samples": int(len(X)), "n_features": 128, "batches": [int(i) for i in np.unique(b)], "train_batch": 1}, "UCI_info")
    z = R[R.k.isin([0, 10])].groupby(["method", "k"])[["acc", "f1", "mae"]].agg(["mean", "std"]).round(3); print(z)
    # figure: per-batch accuracy and concentration error
    fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.6))
    for m, k, ls in [("RF", 0, "--"), ("MLP", 0, "--"), ("RF + re-centring", 10, "-"), ("RF + k samples", 10, "-"), ("MLP + alignment (diag)", 10, "-"), ("MLP + alignment (full)", 10, "-")]:
        d = R[(R.method == m) & (R.k == k)].groupby("batch")[["acc", "mae"]].mean()
        lab = m + (" (k=10)" if k else " (zero-shot)")
        ax[0].plot(d.index, d.acc, ls, marker="o", ms=3, label=lab); ax[1].plot(d.index, d.mae, ls, marker="o", ms=3, label=lab)
    ax[0].set_title("(a) Gas identification"); ax[0].set_xlabel("Test batch"); ax[0].set_ylabel("Accuracy")
    ax[1].set_title("(b) Concentration"); ax[1].set_xlabel("Test batch"); ax[1].set_ylabel("MAE (log10 ppmv)"); ax[1].legend(fontsize=6, ncol=1)
    fig.tight_layout(); savefig(fig, "F8_uci_public_dataset")
    mark_done("s06_uci")
else: print("Section 6 already done.")
