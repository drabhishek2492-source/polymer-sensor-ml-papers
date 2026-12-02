"""# Section 6 - Figures and summary tables for Paper 4 (all read from the saved tables)"""
T1 = load_table("T1_primitives"); T2 = load_table("T2_handshake"); T3 = load_table("T3_merkle_sweep")
T4 = load_table("T4_attack_detection"); T5 = load_table("T5_link_energy"); T6 = load_table("T6_battery_life")
order = ["X25519", "ML-KEM-512", "ML-KEM-768", "Ed25519", "ECDSA P-256", "RSA-2048", "ML-DSA-44", "ML-DSA-65"]
T1 = T1.set_index("alg").loc[order].reset_index(); col = {"classical": PAL[1], "post-quantum": PAL[0]}
if not stage_done("s06"):
    log("starting section s06 ...")
    # F2 sizes and timings
    fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.3))
    x = np.arange(len(T1)); cc = [col[l] for l in T1.level]
    ax[0].bar(x, T1.pk, color=cc); ax[0].set_yscale("log"); ax[0].set(title="(a) Public key (bytes)")
    ax[1].bar(x, T1.ct, color=cc); ax[1].set_yscale("log"); ax[1].set(title="(b) Ciphertext / signature (bytes)")
    w = .27; ax[2].bar(x - w, T1.keygen_us, w, label="keygen", color=PAL[5]); ax[2].bar(x, T1.enc_us, w, label="encaps/sign", color=PAL[4]); ax[2].bar(x + w, T1.dec_us, w, label="decaps/verify", color=PAL[2])
    ax[2].set_yscale("log"); ax[2].set(title="(c) Host time (µs)"); ax[2].legend(frameon=False, ncol=1)
    for a in ax: a.set_xticks(x); a.set_xticklabels(T1.alg, rotation=60, ha="right")
    fig.tight_layout(); savefig(fig, "F2_primitives")
    # F3 handshake bytes
    fig, ax = plt.subplots(1, 2, figsize=(COL_W * 2, 2.1))
    short = ["Classical", "PQ-512", "PQ-768"]; cc = [PAL[1], PAL[0], PAL[5]]
    ax[0].bar(short, T2.total_bytes, color=cc); ax[0].set(ylabel="Bytes over the air", title="(a) Handshake size"); ax[0].set_yscale("log")
    for i, v in enumerate(T2.total_bytes): ax[0].text(i, v * 1.1, f"{int(v)}", ha="center", fontsize=7)
    ax[1].bar(np.arange(3) - .2, T2.node_us, .4, label="sensor node", color=PAL[2]); ax[1].bar(np.arange(3) + .2, T2.gateway_us, .4, label="gateway", color=PAL[4])
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(short); ax[1].set(ylabel="Host time (µs)", title="(b) Handshake compute"); ax[1].legend(frameon=False)
    fig.tight_layout(); savefig(fig, "F3_handshake")
    # F4 Merkle sweep
    fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.2))
    for j, alg in enumerate(["Ed25519", "ML-DSA-44", "ML-DSA-65"]):
        d = T3[T3.alg == alg]
        ax[0].plot(d.B, d.overhead_bytes_per_reading, "o-", ms=3, label=alg, color=PAL[j])
        ax[1].plot(d.B, d.sign_per_reading_us, "o-", ms=3, color=PAL[j])
        ax[2].plot(d.B, d.verify_one_us, "o-", ms=3, color=PAL[j])
    for a, t, yl in zip(ax, ["(a) Overhead per reading", "(b) Signing time per reading", "(c) Verify one reading"], ["Bytes", "µs (host)", "µs (host)"]):
        a.set_xscale("log", base=2); a.set_yscale("log"); a.set(xlabel="Batch size B", title=t, ylabel=yl)
    ax[0].legend(frameon=False); fig.tight_layout(); savefig(fig, "F4_merkle")
    # F5 attack heatmap
    pv = T4.pivot(index="attack", columns="scheme", values="detected").loc[["tamper", "forge", "replay", "reorder", "drop", "truncate"]]
    fig, ax = plt.subplots(figsize=(COL_W + .6, 2.3)); im = ax.imshow(pv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(3)); ax.set_xticklabels(["A", "B", "C"]); ax.set_yticks(range(6)); ax.set_yticklabels(pv.index)
    for i in range(6):
        for j in range(3): ax.text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center", color="white" if pv.values[i, j] > .6 else "black", fontsize=7)
    ax.set_title("Detection rate (A: AEAD only, B: +counter, C: +signed batch)", fontsize=7); fig.colorbar(im, ax=ax, fraction=.05); fig.tight_layout(); savefig(fig, "F5_attacks")
    # F6 airtime / energy
    fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.3))
    for j, alg in enumerate(["Ed25519", "ML-DSA-44", "ML-DSA-65"]):
        d = T5[(T5.link == "BLE") & (T5.alg == alg)]; ax[0].plot(d.B, d.airtime_ms, "o-", ms=3, label=alg, color=PAL[j])
        d = T5[(T5.link == "LoRa SF7") & (T5.alg == alg)]; ax[1].plot(d.B, d.airtime_ms, "o-", ms=3, color=PAL[j])
        d = T5[(T5.link == "LoRa SF12") & (T5.alg == alg)]; ax[2].plot(d.B, d.airtime_ms, "o-", ms=3, color=PAL[j])
    for a, t in zip(ax, ["(a) BLE", "(b) LoRaWAN SF7", "(c) LoRaWAN SF12"]): a.set_xscale("log", base=2); a.set_yscale("log"); a.set(xlabel="Batch size B", title=t, ylabel="Airtime per reading (ms)")
    ax[0].legend(frameon=False); fig.tight_layout(); savefig(fig, "F6_airtime")
    # F7 battery heatmap (slowdown x config)
    L = T6[T6.B.isin([1, 16, 64])].copy(); L["cfg"] = L.alg + " B=" + L.B.astype(str); pv = L.pivot(index="cfg", columns="slow", values="days") / 365
    pv = pv.loc[[f"{a} B={b}" for a in ["Ed25519", "ML-DSA-44", "ML-DSA-65"] for b in (1, 16, 64)]]
    fig, ax = plt.subplots(figsize=(COL_W + .8, 2.7)); im = ax.imshow(pv.values, cmap="viridis", aspect="auto"); ax.grid(False)
    ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels([f"{s}x" for s in pv.columns]); ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]): ax.text(j, i, f"{pv.values[i, j]:.1f}", ha="center", va="center", color="white" if pv.values[i, j] < pv.values.max() * .6 else "black", fontsize=6.5)
    ax.set(xlabel="Assumed MCU slow-down vs host", title="Modelled battery life (years)"); fig.colorbar(im, ax=ax, fraction=.05); fig.tight_layout(); savefig(fig, "F7_battery")
    mark_done("s06")
else: print("Section 6 already done - skipped.")
