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
