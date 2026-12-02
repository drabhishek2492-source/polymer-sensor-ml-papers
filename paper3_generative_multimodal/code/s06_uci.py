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
