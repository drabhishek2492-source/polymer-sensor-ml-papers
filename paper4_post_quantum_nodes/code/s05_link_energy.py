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
