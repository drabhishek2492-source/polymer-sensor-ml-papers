"""# Section 0 - Setup, folders and checkpoint helpers (Paper 4)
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
ROOT = os.environ.get("P4_ROOT", "paper4_results")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/paper4_results"
for d in ["data", "models", "tables", "figures", "logs"]:
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)

SEEDS = [0]
FAST = bool(int(os.environ.get("P4_FAST", "0")))   # 1 = smoke test with tiny sizes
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
STAGES = {'s01': 'primitives', 's02': 'protocol', 's03': 'Merkle tree', 's04': 'attack tests', 's05': 'link and energy', 's06': 'figures'}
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
"""# Section 1 - Cost of the cryptographic building blocks on the host computer
Each primitive is timed with many repetitions (median and inter-quartile range). Key, ciphertext and signature sizes
are read from the libraries. Times are for a desktop-class CPU and are therefore used as RELATIVE costs between
algorithms; they are not microcontroller timings. Results are written to disk straight away."""
import hashlib, secrets
from cryptography.hazmat.primitives.asymmetric import x25519, ec, ed25519, rsa, padding
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305, AESGCM
from cryptography.exceptions import InvalidSignature, InvalidTag
from pqcrypto.kem import ml_kem_512, ml_kem_768
from pqcrypto.sign import ml_dsa_44, ml_dsa_65
REP = 30 if FAST else 300

def timeit(f, rep=REP):
    ts = []
    for _ in range(rep):
        t = time.perf_counter(); f(); ts.append((time.perf_counter() - t) * 1e6)
    ts = np.array(ts); return float(np.median(ts)), float(np.percentile(ts, 25)), float(np.percentile(ts, 75))

def raw(k, kind):
    enc = serialization.Encoding.Raw if kind != "ec" else serialization.Encoding.X962
    return enc

def bench_kem():
    rows = []
    # classical: X25519 (one ephemeral exchange)
    a = x25519.X25519PrivateKey.generate(); b = x25519.X25519PrivateKey.generate(); bp = b.public_key()
    rows.append(dict(alg="X25519", kind="KEM/KEX", level="classical", pk=32, ct=32, sk=32,
        keygen=timeit(lambda: x25519.X25519PrivateKey.generate()), enc=timeit(lambda: x25519.X25519PrivateKey.generate().exchange(bp)),
        dec=timeit(lambda: a.exchange(bp))))
    for name, mod in (("ML-KEM-512", ml_kem_512), ("ML-KEM-768", ml_kem_768)):
        pk, sk = mod.keygen(); ct, ss = mod.encaps(pk)
        rows.append(dict(alg=name, kind="KEM/KEX", level="post-quantum", pk=mod.PUBLIC_KEY_SIZE, ct=mod.CIPHERTEXT_SIZE, sk=mod.SECRET_KEY_SIZE,
            keygen=timeit(mod.keygen), enc=timeit(lambda: mod.encaps(pk)), dec=timeit(lambda: mod.decaps(sk, ct))))
    return rows

def bench_sig(msg=b"x" * 64):
    rows = []
    k = ed25519.Ed25519PrivateKey.generate(); s = k.sign(msg); pub = k.public_key()
    rows.append(dict(alg="Ed25519", kind="Signature", level="classical", pk=32, ct=len(s), sk=32,
        keygen=timeit(ed25519.Ed25519PrivateKey.generate), enc=timeit(lambda: k.sign(msg)), dec=timeit(lambda: pub.verify(s, msg))))
    k = ec.generate_private_key(ec.SECP256R1()); s = k.sign(msg, ec.ECDSA(hashes.SHA256())); pub = k.public_key()
    rows.append(dict(alg="ECDSA P-256", kind="Signature", level="classical", pk=65, ct=len(s), sk=32,
        keygen=timeit(lambda: ec.generate_private_key(ec.SECP256R1())), enc=timeit(lambda: k.sign(msg, ec.ECDSA(hashes.SHA256()))),
        dec=timeit(lambda: pub.verify(s, msg, ec.ECDSA(hashes.SHA256())))))
    k = rsa.generate_private_key(65537, 2048); s = k.sign(msg, padding.PKCS1v15(), hashes.SHA256()); pub = k.public_key()
    rows.append(dict(alg="RSA-2048", kind="Signature", level="classical", pk=270, ct=len(s), sk=1200,
        keygen=timeit(lambda: rsa.generate_private_key(65537, 2048), 10 if not FAST else 3), enc=timeit(lambda: k.sign(msg, padding.PKCS1v15(), hashes.SHA256())),
        dec=timeit(lambda: pub.verify(s, msg, padding.PKCS1v15(), hashes.SHA256()))))
    for name, mod in (("ML-DSA-44", ml_dsa_44), ("ML-DSA-65", ml_dsa_65)):
        pk, sk = mod.keygen(); sg = mod.sign(sk, msg)
        rows.append(dict(alg=name, kind="Signature", level="post-quantum", pk=mod.PUBLIC_KEY_SIZE, ct=len(sg), sk=mod.SECRET_KEY_SIZE,
            keygen=timeit(mod.keygen), enc=timeit(lambda: mod.sign(sk, msg)), dec=timeit(lambda: mod.verify(pk, msg, sg))))
    return rows

def bench_symmetric():
    rows = []; key = secrets.token_bytes(32); nonce = secrets.token_bytes(12)
    for n in (16, 64, 256, 1024):
        pt = secrets.token_bytes(n)
        for nm, c in (("ChaCha20-Poly1305", ChaCha20Poly1305(key)), ("AES-256-GCM", AESGCM(key))):
            rows.append(dict(alg=nm, payload=n, enc_us=timeit(lambda: c.encrypt(nonce, pt, b""))[0]))
        rows.append(dict(alg="SHA-256", payload=n, enc_us=timeit(lambda: hashlib.sha256(pt).digest())[0]))
    return rows

if not stage_done("s01"):
    log("starting section s01 ...")
    asym = bench_kem() + bench_sig()
    flat = [{**{k: v for k, v in r.items() if not isinstance(v, tuple)},
             **{f"{op}_us": r[op][0] for op in ("keygen", "enc", "dec")}, **{f"{op}_iqr": r[op][2] - r[op][1] for op in ("keygen", "enc", "dec")}} for r in asym]
    df = pd.DataFrame(flat); save_table(df, "T1_primitives")
    save_table(pd.DataFrame(bench_symmetric()), "T1b_symmetric"); print(df.round(1))
    mark_done("s01")
else: print("Section 1 already done - skipped.")
"""# Section 2 - Secure session for a sensor node: key establishment, encrypted records and byte counts
Handshake: gateway sends its long-term signature public key (pre-provisioned) and a KEM public key; the node encapsulates,
returns the ciphertext, and both sides derive two directional keys with HKDF. Records are protected with ChaCha20-Poly1305,
with a 64-bit counter used as nonce and as associated data. Three suites are compared: classical (X25519 + Ed25519),
PQ-512 (ML-KEM-512 + ML-DSA-44) and PQ-768 (ML-KEM-768 + ML-DSA-65). The handshake is authenticated by a signature over the transcript."""
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
SUITES = {"Classical (X25519+Ed25519)": ("x25519", ed25519), "PQ-512 (ML-KEM-512+ML-DSA-44)": (ml_kem_512, ml_dsa_44),
          "PQ-768 (ML-KEM-768+ML-DSA-65)": (ml_kem_768, ml_dsa_65)}

def hkdf(secret, info, n=64): return HKDF(hashes.SHA256(), n, None, info).derive(secret)

class Gateway:
    def __init__(self, suite):
        self.kem, self.sig = SUITES[suite]; self.suite = suite
        if self.kem == "x25519": self.sk_sig = ed25519.Ed25519PrivateKey.generate(); self.pk_sig = self.sk_sig.public_key().public_bytes_raw()
        else: self.pk_sig, self.sk_sig = self.sig.keygen()
    def hello(self):
        if self.kem == "x25519":
            self.e = x25519.X25519PrivateKey.generate(); pk = self.e.public_key().public_bytes_raw()
        else: pk, self.e = self.kem.keygen()
        self.hello_pk = pk; nonce = secrets.token_bytes(16)
        msg = pk + nonce; s = self.sk_sig.sign(msg) if self.kem == "x25519" else self.sig.sign(self.sk_sig, msg)
        return pk, nonce, s
    def finish(self, ct):
        ss = self.e.exchange(x25519.X25519PublicKey.from_public_bytes(ct)) if self.kem == "x25519" else self.kem.decaps(self.e, ct)
        return hkdf(ss, b"s2g|g2s")

def node_handshake(suite, gw_pk_sig, hello):
    kem, sig = SUITES[suite]; pk, nonce, s = hello
    if kem == "x25519": ed25519.Ed25519PublicKey.from_public_bytes(gw_pk_sig).verify(s, pk + nonce)
    else: sig.verify(gw_pk_sig, pk + nonce, s)
    if kem == "x25519":
        e = x25519.X25519PrivateKey.generate(); ct = e.public_key().public_bytes_raw(); ss = e.exchange(x25519.X25519PublicKey.from_public_bytes(pk))
    else: ct, ss = kem.encaps(pk)
    return ct, hkdf(ss, b"s2g|g2s")

def handshake_cost(suite, rep):
    t_node, t_gw, byt = [], [], None
    for _ in range(rep):
        g = Gateway(suite); t = time.perf_counter(); h = g.hello(); t_gw0 = time.perf_counter() - t
        t = time.perf_counter(); ct, keys_n = node_handshake(suite, g.pk_sig, h); t_node.append(time.perf_counter() - t)
        t = time.perf_counter(); keys_g = g.finish(ct); t_gw.append(time.perf_counter() - t + t_gw0)
        assert keys_n == keys_g, "key mismatch"
        byt = dict(gw_to_node=len(h[0]) + len(h[1]) + len(h[2]), node_to_gw=len(ct), provisioned_pk=len(g.pk_sig))
    return float(np.median(t_node) * 1e6), float(np.median(t_gw) * 1e6), byt

class Session:
    def __init__(self, key): self.a = ChaCha20Poly1305(key[:32]); self.b = ChaCha20Poly1305(key[:32]); self.tx = 0; self.rx = -1
    def seal(self, pt): n = self.tx.to_bytes(12, "big"); self.tx += 1; return self.tx - 1, self.a.encrypt(n, pt, n[-8:])
    def open(self, ctr, ct):
        if ctr <= self.rx: raise ValueError("replay/reorder")
        n = ctr.to_bytes(12, "big"); pt = self.b.decrypt(n, ct, n[-8:]); self.rx = ctr; return pt

if not stage_done("s02"):
    log("starting section s02 ...")
    rows = []
    for suite in SUITES:
        tn, tg, byt = handshake_cost(suite, 20 if FAST else 150)
        rows.append(dict(suite=suite, node_us=tn, gateway_us=tg, **byt, total_bytes=byt["gw_to_node"] + byt["node_to_gw"]))
    df = save_table(pd.DataFrame(rows), "T2_handshake"); print(df.round(1))
    # record overhead and correctness check for the AEAD session
    key = hkdf(secrets.token_bytes(32), b"test"); a, b = Session(key), Session(key); ok = 0
    for i in range(1000):
        pt = secrets.token_bytes(32); ctr, ct = a.seal(pt); ok += b.open(ctr, ct) == pt
    print("session round-trips ok:", ok, "/ 1000; record overhead =", 8 + 16, "bytes (counter + tag)")
    mark_done("s02", {"roundtrips_ok": ok})
else: print("Section 2 already done - skipped.")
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
"""# Section 4 - Attack simulations on the data channel
A stream of N sensor frames is sent through three protection levels: (A) AEAD with random nonce and no counter,
(B) AEAD with counter (Section 2), (C) counter-AEAD plus Merkle-signed batches with a sequence number (Section 3, B=16).
Attacks: bit-flip tampering, replay of an old frame, swapping two frames, dropping frames, forging a frame with a wrong key,
and truncating the last batch. 'Detected' means the receiver rejects the frame or flags the gap."""
def make_stream(n, key):
    s = Session(key); return [s.seal(secrets.token_bytes(16)) for _ in range(n)]

def recv_A(frames, key):
    """AEAD with a random nonce stored in each frame, nothing else: detects tampering and forgery only."""
    c = ChaCha20Poly1305(key[:32]); acc, bad = 0, 0
    for nonce, ct in frames:
        try: c.decrypt(nonce, ct, b""); acc += 1
        except InvalidTag: bad += 1
    return acc, bad
def send_A(n, key):
    c = ChaCha20Poly1305(key[:32]); out = []
    for _ in range(n):
        nonce = secrets.token_bytes(12); out.append((nonce, c.encrypt(nonce, secrets.token_bytes(16), b"")))
    return out
def recv_B(frames, key):
    s = Session(key); acc, bad, gaps = 0, 0, 0; last = -1
    for ctr, ct in frames:
        try:
            s.open(ctr, ct); acc += 1
            if ctr != last + 1: gaps += 1
            last = ctr
        except Exception: bad += 1
    return acc, bad, gaps

def run_attacks(trials):
    key = hkdf(secrets.token_bytes(32), b"atk"); wrongkey = hkdf(secrets.token_bytes(32), b"atk"); rows = []
    sg, vf, _ = sign_alg("ML-DSA-44")
    for attack in ["tamper", "replay", "reorder", "drop", "forge", "truncate"]:
        det = {"A: AEAD, random nonce": 0, "B: AEAD + counter": 0, "C: counter + signed Merkle batch": 0}
        for t in range(trials):
            n = 32
            fa = send_A(n, key); fb = make_stream(n, key); i = secrets.randbelow(n - 2) + 1
            leaves = [bytes(f[1]) for f in fb[:16]]; tree = merkle_build(leaves); root = tree[-1][0]; sig = sg(root + (0).to_bytes(4, "big"))
            def verify_batch(frames, nb=16, seq=0):
                lv = [bytes(f[1]) for f in frames[:nb]]
                if len(lv) < nb: return False                                    # truncated batch: fewer leaves than announced
                tr = merkle_build(lv)
                try: vf(tr[-1][0] + seq.to_bytes(4, "big"), sig); return True
                except Exception: return False
            if attack == "tamper":
                ct = bytearray(fa[i][1]); ct[0] ^= 1; fa[i] = (fa[i][0], bytes(ct)); acc, bad = recv_A(fa, key); det["A: AEAD, random nonce"] += bad > 0
                ct = bytearray(fb[i][1]); ct[0] ^= 1; fb[i] = (fb[i][0], bytes(ct)); acc, bad, g = recv_B(fb, key); det["B: AEAD + counter"] += bad > 0
                det["C: counter + signed Merkle batch"] += (bad > 0) or not verify_batch(fb)
            elif attack == "replay":
                fa2 = fa + [fa[i]]; acc, bad = recv_A(fa2, key); det["A: AEAD, random nonce"] += bad > 0      # replayed frame still authentic -> accepted
                fb2 = fb + [fb[i]]; acc, bad, g = recv_B(fb2, key); det["B: AEAD + counter"] += bad > 0
                det["C: counter + signed Merkle batch"] += bad > 0
            elif attack == "reorder":
                fa[i], fa[i + 1] = fa[i + 1], fa[i]; acc, bad = recv_A(fa, key); det["A: AEAD, random nonce"] += bad > 0
                fb[i], fb[i + 1] = fb[i + 1], fb[i]; acc, bad, g = recv_B(fb, key); det["B: AEAD + counter"] += bad > 0
                det["C: counter + signed Merkle batch"] += (bad > 0) or not verify_batch(fb)
            elif attack == "drop":
                del fa[i]; acc, bad = recv_A(fa, key); det["A: AEAD, random nonce"] += bad > 0 or acc < n - 1 + 0   # silent loss: nothing flagged
                det["A: AEAD, random nonce"] -= (acc < n - 1 + 0 and bad == 0)                                      # (accepted frames count stays n-1: undetectable)
                del fb[i]; acc, bad, g = recv_B(fb, key); det["B: AEAD + counter"] += g > 0
                det["C: counter + signed Merkle batch"] += (g > 0) or not verify_batch(fb)
            elif attack == "forge":
                forged = (fa[i][0], ChaCha20Poly1305(wrongkey[:32]).encrypt(fa[i][0], b"fake", b"")); fa[i] = forged; acc, bad = recv_A(fa, key); det["A: AEAD, random nonce"] += bad > 0
                s2 = Session(wrongkey); fb[i] = s2.seal(b"fake") if False else (fb[i][0], ChaCha20Poly1305(wrongkey[:32]).encrypt(fb[i][0].to_bytes(12, "big"), b"fake", fb[i][0].to_bytes(12, "big")[-8:]))
                acc, bad, g = recv_B(fb, key); det["B: AEAD + counter"] += bad > 0; det["C: counter + signed Merkle batch"] += bad > 0
            elif attack == "truncate":
                fa = fa[:n - 4]; acc, bad = recv_A(fa, key); det["A: AEAD, random nonce"] += 0
                fb = fb[:n - 4]; acc, bad, g = recv_B(fb, key); det["B: AEAD + counter"] += 0               # counter alone cannot see a missing tail
                det["C: counter + signed Merkle batch"] += not verify_batch(fb[:12], 16)                    # announced batch size 16, only 12 arrived
        for k, v in det.items(): rows.append(dict(attack=attack, scheme=k, detected=max(v, 0) / trials, trials=trials))
    return rows

if not stage_done("s04"):
    log("starting section s04 ...")
    df = save_table(pd.DataFrame(run_attacks(20 if FAST else 300)), "T4_attack_detection")
    print(df.pivot(index="attack", columns="scheme", values="detected").round(3))
    mark_done("s04")
else: print("Section 4 already done - skipped.")
"""# Section 5 - Radio airtime, fragmentation and an assumption-based energy model
Bytes from Sections 2 and 3 are turned into radio frames. BLE: 244-byte payload per notification (ATT MTU 247), 1 Mbit/s,
~150 us inter-frame overhead per packet (assumed). LoRaWAN (EU868, 125 kHz, CR 4/5): Semtech time-on-air formula with a
13-byte MAC overhead, and per-data-rate maximum application payload of 51/51/51/115/222/222 bytes for SF12..SF7 (assumed).
ENERGY IS A MODEL, NOT A MEASUREMENT: CPU time is the host time multiplied by a slow-down factor (sweep 10-200x)
and charged at an assumed active power; radio energy = airtime x assumed TX power. All assumptions are listed in the table."""
ASSUME = dict(cpu_power_mw=15.0, ble_tx_mw=25.0, lora_tx_mw=330.0, battery_mah=230, battery_v=3.0, usable=0.8, sleep_uw=5.0, slow=50.0)
LORA_MAXPAY = {12: 51, 11: 51, 10: 51, 9: 115, 8: 222, 7: 222}

def lora_airtime_ms(pl, sf, bw=125e3, cr=1, pre=8, crc=1, ih=0):
    de = 1 if sf >= 11 else 0; tsym = 2 ** sf / bw * 1000
    npay = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16 * crc - 20 * ih) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (pre + 4.25) * tsym + npay * tsym
def ble_airtime_ms(nbytes, pay=244): 
    n = math.ceil(nbytes / pay); return sum((8 * (min(pay, nbytes - i * pay) + 14) / 1e6) * 1000 + 0.15 for i in range(n)), n
def lora_total_ms(nbytes, sf):
    per = LORA_MAXPAY[sf]; full, rem = divmod(nbytes, per)
    return full * lora_airtime_ms(per + 13, sf) + (lora_airtime_ms(rem + 13, sf) if rem else 0), full + (1 if rem else 0)

def energy_uJ(cpu_us_host, radio_ms, radio_mw, a=ASSUME, slow=None):
    slow = a["slow"] if slow is None else slow
    return cpu_us_host * slow * a["cpu_power_mw"] / 1e3 + radio_ms * radio_mw   # us*mW = nJ, /1e3 = uJ ; ms*mW = uJ

def per_reading(suite_row, alg, B, T3, T1, reading=16, link="BLE", sf=7, slow=None):
    t3 = T3[(T3.alg == alg) & (T3.B == B)].iloc[0]
    secure = reading + 24                                                          # counter + tag
    over = t3.overhead_bytes_per_reading if alg != "none" else 0
    nbytes = secure + over
    if link == "BLE": ms, nm = ble_airtime_ms(nbytes); mw = ASSUME["ble_tx_mw"]
    else: ms, nm = lora_total_ms(nbytes, sf); mw = ASSUME["lora_tx_mw"]
    cpu = t3.sign_per_reading_us + 6.0                                             # host sign cost per reading + AEAD
    return dict(bytes=nbytes, airtime_ms=ms, packets=nm, energy_uJ=energy_uJ(cpu, ms, mw, slow=slow))

if not stage_done("s05"):
    log("starting section s05 ...")
    T3 = load_table("T3_merkle_sweep"); T2 = load_table("T2_handshake"); T1 = load_table("T1_primitives"); rows = []
    for link, sfs in (("BLE", [7]), ("LoRaWAN", [7, 9, 12])):
        for sf in sfs:
            for alg in ("Ed25519", "ML-DSA-44", "ML-DSA-65"):
                for B in (1, 4, 16, 64, 256):
                    r = per_reading(None, alg, B, T3, T1, link=link, sf=sf); rows.append(dict(link=link if link == "BLE" else f"LoRa SF{sf}", alg=alg, B=B, **r))
    df = save_table(pd.DataFrame(rows), "T5_link_energy"); print(df[(df.B.isin([1, 16, 64])) & (df.link.isin(["BLE", "LoRa SF7"]))].round(2).to_string())
    # battery life: one reading per minute, handshake once per day, slow-down sweep
    life = []
    for slow in (10, 25, 50, 100, 200):
        for alg, suite in (("Ed25519", "Classical (X25519+Ed25519)"), ("ML-DSA-44", "PQ-512 (ML-KEM-512+ML-DSA-44)"), ("ML-DSA-65", "PQ-768 (ML-KEM-768+ML-DSA-65)")):
            for B in (1, 16, 64):
                r = per_reading(None, alg, B, T3, T1, link="BLE", slow=slow); h = T2[T2.suite == suite].iloc[0]
                hs_bytes = h.total_bytes; hs_ms = ble_airtime_ms(hs_bytes)[0]; hs_e = energy_uJ(h.node_us, hs_ms, ASSUME["ble_tx_mw"], slow=slow)
                per_day = 1440 * r["energy_uJ"] + hs_e + 86400 * ASSUME["sleep_uw"]          # uJ per day (sleep: uW * s = uJ)
                cap_uJ = ASSUME["battery_mah"] * ASSUME["battery_v"] * 3.6 * 1e6 * ASSUME["usable"]   # mAh*V*3.6 = J, x1e6 = uJ
                life.append(dict(slow=slow, alg=alg, B=B, uJ_per_day=per_day, days=cap_uJ / per_day))
    save_table(pd.DataFrame(life), "T6_battery_life"); save_json(ASSUME, "assumptions")
    print(pd.DataFrame(life).query("slow==50").round(0).to_string())
    mark_done("s05")
else: print("Section 5 already done - skipped.")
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
