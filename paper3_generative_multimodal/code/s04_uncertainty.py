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
