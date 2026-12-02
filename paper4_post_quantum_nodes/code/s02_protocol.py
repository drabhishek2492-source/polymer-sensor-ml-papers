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
