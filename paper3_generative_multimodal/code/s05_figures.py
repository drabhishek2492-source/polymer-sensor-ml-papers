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
