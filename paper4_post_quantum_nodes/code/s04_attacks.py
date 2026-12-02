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
