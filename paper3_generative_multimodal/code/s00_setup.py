"""# Section 0 - Setup, folders and checkpoint helpers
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
ROOT = os.environ.get("P3_ROOT", "paper3_results")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = "/content/drive/MyDrive/paper3_results"
for d in ["data", "models", "tables", "figures", "logs"]:
    os.makedirs(f"{ROOT}/{d}", exist_ok=True)

SEEDS = [0, 1, 2]
FAST = bool(int(os.environ.get("P3_FAST", "0")))   # 1 = smoke test with tiny sizes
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
STAGES = {'s00': 'setup', 's01': 'simulator and data', 's02': 'baselines', 's03': 'deep models (longest)', 's04': 'uncertainty', 's05': 'figures', 's06': 'public UCI data set (optional)'}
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
