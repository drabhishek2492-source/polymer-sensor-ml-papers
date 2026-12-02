"""# Section 3 - Merkle-tree batch signing of sensor readings
Instead of signing every reading (large PQ signature each time), B readings are hashed into a Merkle tree and only the root
(plus batch id and time) is signed. Each reading then carries its authentication path (log2 B hashes of 32 bytes). Per-reading
overhead is therefore sig/B + 32*log2(B). The batch-size sweep is saved as a table."""
def H(b): return hashlib.sha256(b).digest()
def merkle_build(leaves):
    lv = [H(b"\x00" + x) for x in leaves]; tree = [lv]
    while len(lv) > 1:
        if len(lv) % 2: lv = lv + [lv[-1]]
        lv = [H(b"\x01" + lv[i] + lv[i + 1]) for i in range(0, len(lv), 2)]; tree.append(lv)
    return tree
def merkle_path(tree, i):
    p = []
    for lv in tree[:-1]:
        if len(lv) % 2: lv = lv + [lv[-1]]
        p.append(lv[i ^ 1]); i //= 2
    return p
def merkle_verify(leaf, i, path, root):
    h = H(b"\x00" + leaf)
    for s in path: h = H(b"\x01" + (h + s if i % 2 == 0 else s + h)); i //= 2
    return h == root
def sign_alg(name):
    if name == "Ed25519":
        k = ed25519.Ed25519PrivateKey.generate(); pub = k.public_key()
        return (lambda m: k.sign(m)), (lambda m, s: pub.verify(s, m)), 64
    mod = {"ML-DSA-44": ml_dsa_44, "ML-DSA-65": ml_dsa_65}[name]; pk, sk = mod.keygen()
    return (lambda m: mod.sign(sk, m)), (lambda m, s: mod.verify(pk, m, s)), mod.SIGNATURE_SIZE

if not stage_done("s03"):
    log("starting section s03 ...")
    rows = []; BS = [1, 2, 4, 8, 16, 32, 64, 128, 256]; READING = 16
    for alg in ("Ed25519", "ML-DSA-44", "ML-DSA-65"):
        sg, vf, sl = sign_alg(alg)
        for B in BS:
            leaves = [secrets.token_bytes(READING) for _ in range(B)]
            ts, tv = [], []
            for _ in range(10 if FAST else 60):
                t = time.perf_counter(); tree = merkle_build(leaves); root = tree[-1][0]; s = sg(root + b"batch"); ts.append(time.perf_counter() - t)
                t = time.perf_counter(); ok = all(merkle_verify(leaves[0], 0, merkle_path(tree, 0), root) for _ in range(1)); vf(root + b"batch", s); tv.append(time.perf_counter() - t)
                assert ok
            pathb = 32 * int(math.ceil(math.log2(B))) if B > 1 else 0
            rows.append(dict(alg=alg, B=B, sign_batch_us=np.median(ts) * 1e6, sign_per_reading_us=np.median(ts) * 1e6 / B, verify_one_us=np.median(tv) * 1e6,
                             overhead_bytes_per_reading=sl / B + pathb, sig_bytes=sl, path_bytes=pathb))
    df = save_table(pd.DataFrame(rows), "T3_merkle_sweep"); print(df[df.B.isin([1, 16, 64])].round(1))
    mark_done("s03")
else: print("Section 3 already done - skipped.")
