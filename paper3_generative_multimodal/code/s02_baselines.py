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
