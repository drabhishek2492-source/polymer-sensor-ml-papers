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
