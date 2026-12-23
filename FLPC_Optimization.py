"""
AI321 - Computational Intelligence
Assignment (4) Mini Project - Task (2) Optimization
Optimizing the Fuzzy Logic Contrast Enhancement system using GA, PSO and ACO

1 Sarah Mohamed Ayman 24030300
2 Mennatallah Mohamed Mahdi 24030258
3 Abdelrahman Sameh Mryat 24030187
"""

import argparse
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ===== 1. Fuzzy system (same as Task 1, but with tunable parameters) =====
LEVELS = np.arange(256, dtype=float)
EPS = 1e-12

# Search space of the parameters to optimize: theta = (alpha, d, b)
#   alpha : Sugeno enhancement amount        [0.0, 1.0]
#   d     : end of the Dark set               [70, 120]   (Task 1 value: 100)
#   b     : start of the Bright set           [130, 180]  (Task 1 value: 150)
LOW = np.array([0.0, 70.0, 130.0])
HIGH = np.array([1.0, 120.0, 180.0])
NAMES = ["alpha", "d", "b"]
DEFAULT = np.array([0.4, 100.0, 150.0])          # Task 1 (manual design)
PSNR_MIN = 20.0                                   # fidelity constraint (dB)


def trapmf(x, a, b, c, d):
    rise = (x - a) / (b - a)
    fall = (d - x) / (d - c)
    return np.clip(np.minimum(rise, fall), 0.0, 1.0)


def fuzzify(theta):
    _, d, b = theta
    dark = trapmf(LEVELS, -1, 0, d - 50, d)
    medium = trapmf(LEVELS, d - 30, 125, 125, b + 30)
    bright = trapmf(LEVELS, b, b + 55, 255, 256)
    return np.stack([dark, medium, bright], axis=1)


def build_lut(theta):
    alpha = theta[0]
    firing = fuzzify(theta)
    darker = LEVELS * (1.0 - alpha)
    same = LEVELS
    brighter = LEVELS + alpha * (255.0 - LEVELS)
    outputs = np.stack([darker, same, brighter], axis=1)
    values = (firing * outputs).sum(axis=1) / (firing.sum(axis=1) + EPS)
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


# ===== 2. Image quality measures =====
def mse(a, b):
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))


def psnr(a, b):
    e = mse(a, b)
    return float("inf") if e == 0 else 10.0 * np.log10(255.0 ** 2 / e)


def entropy(image):
    p = np.bincount(image.ravel(), minlength=256) / image.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def make_demo_image():
    height, width = 360, 540
    image = np.tile(np.linspace(85, 160, width), (height, 1)).astype(np.uint8)
    cv2.circle(image, (140, 180), 90, 60, -1)
    cv2.rectangle(image, (300, 70), (480, 290), 195, -1)
    triangle = np.array([[230, 330], [300, 240], [370, 330]])
    cv2.fillPoly(image, [triangle], 125)
    noise = np.random.default_rng(0).normal(0, 3, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


# ===== 3. Objective (fitness) function - to be MAXIMIZED =====
class Objective:
    """F = contrast gain x entropy retention, with a penalty if PSNR < 20 dB.
    Everything is computed from the 256-bin histogram of the image, so one
    evaluation is exact and very fast (no need to touch every pixel)."""

    def __init__(self, image):
        self.hist = np.bincount(image.ravel(), minlength=256).astype(float)
        self.p = self.hist / self.hist.sum()
        self.std0 = self._std(np.arange(256))
        self.ent0 = self._entropy(np.arange(256))
        self.evals = 0

    def _std(self, mapping):
        mean = (self.p * mapping).sum()
        return np.sqrt((self.p * (mapping - mean) ** 2).sum())

    def _entropy(self, mapping):
        q = np.bincount(np.rint(mapping).astype(int), weights=self.p, minlength=256)
        q = q[q > 0]
        return -(q * np.log2(q)).sum()

    def __call__(self, theta):
        self.evals += 1
        lut = build_lut(theta).astype(float)
        gain = self._std(lut) / self.std0
        keep = self._entropy(lut) / self.ent0
        mse_val = (self.p * (lut - np.arange(256)) ** 2).sum()
        ps = 100.0 if mse_val == 0 else 10 * np.log10(255.0 ** 2 / mse_val)
        penalty = max(0.0, PSNR_MIN - ps) / PSNR_MIN * 5.0
        return gain * keep - penalty


# ===== 4. Genetic Algorithm =====
def run_ga(f, rng, pop=30, gens=40, pc=0.8, pm=0.2, elite=2, k=3):
    dim = len(LOW)
    X = rng.random((pop, dim))
    fit = np.array([f(LOW + x * (HIGH - LOW)) for x in X])
    history = []
    for _ in range(gens):
        order = np.argsort(-fit)
        history.append(fit[order[0]])
        new = [X[i].copy() for i in order[:elite]]            # elitism
        while len(new) < pop:
            # tournament selection of two parents
            pa = []
            for _p in range(2):
                idx = rng.integers(0, pop, k)
                pa.append(X[idx[np.argmax(fit[idx])]])
            c1, c2 = pa[0].copy(), pa[1].copy()
            if rng.random() < pc:                              # arithmetic crossover
                w = rng.random(dim)
                c1, c2 = w * pa[0] + (1 - w) * pa[1], (1 - w) * pa[0] + w * pa[1]
            for c in (c1, c2):
                mask = rng.random(dim) < pm                    # gaussian mutation
                c[mask] += rng.normal(0, 0.1, mask.sum())
                new.append(np.clip(c, 0, 1))
        X = np.array(new[:pop])
        fit = np.array([f(LOW + x * (HIGH - LOW)) for x in X])
    best = np.argmax(fit)
    history.append(fit[best])
    return LOW + X[best] * (HIGH - LOW), fit[best], np.array(history)


# ===== 5. Particle Swarm Optimization =====
def run_pso(f, rng, pop=30, iters=40, w=0.7, c1=1.5, c2=1.5):
    dim = len(LOW)
    X = rng.random((pop, dim))
    V = rng.uniform(-0.1, 0.1, (pop, dim))
    fit = np.array([f(LOW + x * (HIGH - LOW)) for x in X])
    pbest, pfit = X.copy(), fit.copy()
    g = np.argmax(pfit)
    gbest, gfit = pbest[g].copy(), pfit[g]
    history = []
    for _ in range(iters):
        history.append(gfit)
        r1, r2 = rng.random((pop, dim)), rng.random((pop, dim))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        X = np.clip(X + V, 0, 1)
        fit = np.array([f(LOW + x * (HIGH - LOW)) for x in X])
        better = fit > pfit
        pbest[better], pfit[better] = X[better], fit[better]
        g = np.argmax(pfit)
        if pfit[g] > gfit:
            gbest, gfit = pbest[g].copy(), pfit[g]
    history.append(gfit)
    return LOW + gbest * (HIGH - LOW), gfit, np.array(history)


# ===== 6. Ant Colony Optimization (discretized, one pheromone table per parameter) =====
GRID = [np.linspace(LOW[i], HIGH[i], n) for i, n in enumerate([101, 51, 51])]


def run_aco(f, rng, ants=30, iters=40, rho=0.15, Q=1.0, n_elite=5):
    tau = [np.ones(len(g)) for g in GRID]                     # pheromone tables
    best_theta, best_fit = None, -np.inf
    history = []
    for _ in range(iters):
        choices = np.zeros((ants, len(GRID)), dtype=int)
        fits = np.zeros(ants)
        for a in range(ants):                                 # each ant builds a solution
            for i, g in enumerate(GRID):
                prob = tau[i] / tau[i].sum()
                choices[a, i] = rng.choice(len(g), p=prob)
            theta = np.array([GRID[i][choices[a, i]] for i in range(len(GRID))])
            fits[a] = f(theta)
            if fits[a] > best_fit:
                best_fit, best_theta = fits[a], theta.copy()
        for i in range(len(GRID)):                            # evaporation
            tau[i] *= (1 - rho)
        top = np.argsort(-fits)[:n_elite]                     # elite ants deposit pheromone
        for a in top:
            for i in range(len(GRID)):
                tau[i][choices[a, i]] += Q * max(fits[a], 0.0)
        gi = [int(np.argmin(np.abs(GRID[i] - best_theta[i]))) for i in range(len(GRID))]
        for i in range(len(GRID)):                            # global-best reinforcement
            tau[i][gi[i]] += Q * max(best_fit, 0.0)
            tau[i] = np.maximum(tau[i], 1e-3)                 # keep some exploration
        history.append(best_fit)
    return best_theta, best_fit, np.array(history)


ALGOS = {"GA": run_ga, "PSO": run_pso, "ACO": run_aco}
COLORS = {"GA": "tab:blue", "PSO": "tab:green", "ACO": "tab:red"}


# ===== 7. Experiment =====
def main():
    parser = argparse.ArgumentParser(description="GA / PSO / ACO tuning of the fuzzy contrast system")
    parser.add_argument("image", nargs="?", help="path to an image (optional)")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()

    if args.image:
        image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise SystemExit(f"Cannot read image: {args.image}")
    else:
        image = make_demo_image()

    obj = Objective(image)
    base_fit = obj(DEFAULT)
    print(f"Task-1 (manual) parameters {DEFAULT}  ->  fitness {base_fit:.4f}\n")

    results = {}
    for name, fn in ALGOS.items():
        thetas, fits, hists, times, evals = [], [], [], [], []
        for run in range(args.runs):
            rng = np.random.default_rng(1000 + run)
            obj.evals = 0
            t0 = time.perf_counter()
            theta, fit, hist = fn(obj, rng)
            times.append(time.perf_counter() - t0)
            evals.append(obj.evals)
            thetas.append(theta); fits.append(fit); hists.append(hist)
        fits = np.array(fits)
        b = int(np.argmax(fits))
        results[name] = dict(theta=thetas[b], best=fits[b], mean=fits.mean(), std=fits.std(),
                             worst=fits.min(), time=np.mean(times), evals=evals[0],
                             hist=np.nanmean(np.array(hists), axis=0), all=fits,
                             thetas=np.array(thetas))
        r = results[name]
        print(f"{name}: best={r['best']:.4f} mean={r['mean']:.4f} std={r['std']:.4f} "
              f"worst={r['worst']:.4f} time={r['time']*1000:.0f} ms evals={r['evals']}")
        print(f"     best theta: alpha={r['theta'][0]:.3f}  d={r['theta'][1]:.1f}  b={r['theta'][2]:.1f}")

    # ---- image quality of every solution ----
    rows = [("Original", None), ("Task 1 (manual)", DEFAULT)] + [(n, results[n]["theta"]) for n in ALGOS]
    print("\n{:<16}{:>9}{:>9}{:>9}{:>9}{:>9}{:>9}".format(
        "System", "Contrast", "MSE", "PSNR", "Entropy", "Min", "Max"))
    table = {}
    for label, th in rows:
        im = image if th is None else build_lut(th)[image]
        m = mse(image, im)
        p = psnr(image, im)
        table[label] = dict(contrast=im.std(), mse=m, psnr=p, entropy=entropy(im),
                            lo=int(im.min()), hi=int(im.max()), image=im)
        print("{:<16}{:>9.2f}{:>9.2f}{:>9.2f}{:>9.3f}{:>9d}{:>9d}".format(
            label, im.std(), m, p, entropy(im), im.min(), im.max()))

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for n in ALGOS:
        ax.plot(results[n]["hist"], color=COLORS[n], lw=2, label=n)
    ax.axhline(base_fit, color="gray", ls="--", label="Task 1 (manual)")
    ax.set_xlabel("Iteration / generation"); ax.set_ylabel("Best fitness (mean of runs)")
    ax.set_title("Convergence curves"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("fig_convergence.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([results[n]["all"] for n in ALGOS])
    ax.set_xticklabels(list(ALGOS))
    ax.set_ylabel("Best fitness per run"); ax.set_title(f"Fitness over {args.runs} independent runs")
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig("fig_boxplot.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    labels = ["Original", "Task 1 (manual)", "GA", "PSO", "ACO"]
    for a, lb in zip(ax.ravel()[:5], labels):
        a.imshow(table[lb]["image"], cmap="gray", vmin=0, vmax=255)
        a.set_title(lb if lb == "Original" else f"{lb}  (contrast {table[lb]['contrast']:.1f})")
        a.axis("off")
    a = ax.ravel()[5]
    a.plot(LEVELS, LEVELS, "--", color="gray", label="No change")
    a.plot(LEVELS, build_lut(DEFAULT), color="black", label="Task 1")
    for n in ALGOS:
        a.plot(LEVELS, build_lut(results[n]["theta"]), color=COLORS[n], label=n)
    a.set_title("Input-output curves"); a.legend()
    fig.tight_layout(); fig.savefig("fig_images.png", dpi=120); plt.close(fig)

    sets = [("Task 1 (manual)", DEFAULT)] + [(n, results[n]["theta"]) for n in ALGOS]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6), sharey=True)
    for a, (n, th) in zip(ax, sets):
        f_ = fuzzify(th)
        for c, nm in enumerate(["Dark", "Medium", "Bright"]):
            a.plot(LEVELS, f_[:, c], label=nm)
        a.set_title(f"{n}\nalpha={th[0]:.2f}, d={th[1]:.0f}, b={th[2]:.0f}")
        a.set_xlabel("Pixel intensity")
    ax[0].legend(); ax[0].set_ylabel("Membership")
    fig.tight_layout(); fig.savefig("fig_membership.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, lb in zip(ax, ["GA", "PSO", "ACO"]):
        a.hist(table[lb]["image"].ravel(), bins=256, range=(0, 255), color=COLORS[lb])
        a.set_title(f"Histogram: {lb}")
    fig.tight_layout(); fig.savefig("fig_hist.png", dpi=120); plt.close(fig)

    cv2.imwrite("original.png", image)
    np.save("results.npy", {"results": results, "table": {k: {kk: vv for kk, vv in v.items() if kk != "image"}
                                                          for k, v in table.items()}, "base": base_fit}, allow_pickle=True)


if __name__ == "__main__":
    main()
