# run_experiments_d50
import os
import re
import subprocess
import sys
import time
import matplotlib
matplotlib.use("Agg")  
import torch

# Lanzador del juego en D = 50 dimensiones: cada corrida es un proceso propio (DIM=50)
# y escribe en out_<pista>_d50.
DIM = 50
BATCH = 256           # el truco del Laplaciano repite el batch DIM veces; se usa 256 para que cada paso sea asequible
ITERS = 30000         # igual que en DIM = 2 
FRESH_START = True    # False para retomar tras una interrupción

HAS_GPU = torch.cuda.is_available()
GPU_SLOTS = 4 if HAS_GPU else 0    # corridas simultáneas en GPU
CPU_SLOTS = 0 if HAS_GPU else 3    # corridas simultáneas en CPU
print(f"GPU: {torch.cuda.get_device_name(0) if HAS_GPU else 'none'} | D = {DIM}, batch {BATCH}"
      f" | runs at the same time: {GPU_SLOTS} on the GPU + {CPU_SLOTS} on CPU cores")

RUNS = [("the_fork", "0"), ("the_fork", "1"), ("the_fork_hammers", "0"), ("the_fork_hammers", "1"),
        ("one_gap_pillar", "0"), ("one_gap_pillar", "1"), ("hammer_gates", "0"), ("hammer_gates", "1"), ("one_gap", "0"), ("one_gap", "1")]

def folder(c, seed):
    return f"out_{c}_d{DIM}" + ("" if seed == "0" else f"_seed{seed}")


def iters_done(c, seed):
    """Iteraciones alcanzadas por una corrida, leídas de la última línea 'it N' de su out.txt."""
    try:
        with open(os.path.join(folder(c, seed), "out.txt"), encoding="utf-8") as f:
            found = re.findall(r"^it\s+(\d+)", f.read(), flags=re.M)
        return min(int(found[-1]), ITERS) if found else 0
    except OSError:
        return 0

def say(msg):
    """print() que antes borra la línea de la barra de progreso."""
    sys.stdout.write("\r" + " " * 110 + "\r")
    print(msg)

def bar(n_done, running_list, width=30):
    total = len(RUNS) * ITERS
    its = n_done * ITERS + sum(iters_done(c, seed) for c, seed, *_ in running_list)
    frac = min(its / total, 1.0)
    el = time.time() - t_all
    eta = int(el * (1 - frac) / frac) if frac > 0 else 0
    b = "#" * int(width * frac) + "-" * (width - int(width * frac))
    sys.stdout.write(f"\rtotal [{b}] {100 * frac:5.1f}% | runs {n_done}/{len(RUNS)} finished, {len(running_list)} running"
                     f" | ETA {eta // 3600:02d}:{eta % 3600 // 60:02d}:{eta % 60:02d}  ")
    sys.stdout.flush()

# Si es inicio limpio, borra los modelos guardados para reentrenar.
if FRESH_START:
    for c, seed in RUNS:
        ckpt = os.path.join(folder(c, seed), "model.pt")
        if os.path.exists(ckpt):
            os.remove(ckpt)
            print("removed", ckpt)

# Planificador: lanza corridas en los slots libres y revisa cuáles terminaron.
t_all = time.time()
pending, running, failed = list(RUNS), [], []
free = ["cuda"] * GPU_SLOTS + ["cpu"] * CPU_SLOTS
while pending or running:
    while pending and free:
        (c, seed), dev = pending.pop(0), free.pop(0)
        os.makedirs(folder(c, seed), exist_ok=True)
        env = dict(os.environ, COURSE=c, SEED=seed, RETRAIN="0", MPLBACKEND="Agg", DEVICE=dev,
                   DIM=str(DIM), BATCH=str(BATCH), ITERS=str(ITERS))
        if dev == "cpu":
            env.update(THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        console = open(os.path.join(folder(c, seed), "console.txt"), "w", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "apac_fallguys_v3.py"], env=env,
                                stdout=console, stderr=subprocess.STDOUT)
        running.append((c, seed, dev, proc, console, time.time()))
        say(f"started  {c} seed {seed} on {dev}  (console output: {folder(c, seed)}/console.txt)")
    for item in list(running):
        c, seed, dev, proc, console, t0 = item
        if proc.poll() is not None:
            console.close()
            running.remove(item)
            free.insert(0, dev) if dev == "cuda" else free.append(dev)
            status = "done" if proc.returncode == 0 else f"FAILED (code {proc.returncode})"
            if proc.returncode != 0:
                failed.append((c, seed))
            say(f"{status:8s} {c} seed {seed} on {dev}  after {(time.time() - t0) / 60:.1f} min")
    bar(len(RUNS) - len(pending) - len(running), running)
    time.sleep(5)

sys.stdout.write("\r" + " " * 110 + "\r")
if failed:
    print("failed runs (see their console.txt):", failed)
print(f"all runs finished after {(time.time() - t_all) / 60:.1f} min")

# Reporte unificado de las corridas D = 50 (summary.txt, summary.csv, summary.png) en summary_d50,
# para no sobrescribir el resumen   D = 2.
import apac_fallguys_v3 as apac
os.makedirs("summary_d50", exist_ok=True)
for c, seed in RUNS:
    src = os.path.join(folder(c, seed), "metrics.json")
    if os.path.exists(src):
        dst = os.path.join("summary_d50", os.path.basename(folder(c, seed)))
        os.makedirs(dst, exist_ok=True)
        with open(src, encoding="utf-8") as fi, open(os.path.join(dst, "metrics.json"), "w", encoding="utf-8") as fo:
            fo.write(fi.read())
apac.write_summary("summary_d50")
