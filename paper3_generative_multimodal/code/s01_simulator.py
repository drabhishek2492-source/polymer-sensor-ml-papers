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
