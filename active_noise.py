"""week 5 noisy active motion in a uniform field (+ Week 6 position-update check)
Model: independent particles start at the origin facing +x and self-propel at v along
the heading theta, with translational and rotational noise. In a uniform field both
nodes read v, so vbar = v and the field term Cw (vR - vL)/W vanishes; only Omega0 and
noise turn the heading.

Checks
  1. orientation memory, Omega0 = 0: <cos(theta(t) - theta(0))> vs exp(-D_R t)
  2. noise off: reproduces Week 2's forward Euler (trajectory.py), straight run + circle
  3. Week 6, Omega0 = 0: mean x(T) vs continuous time + the left-endpoint sum the update implies

µm, s, rad. Illustrative values, not measurements.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% inputs -- fixed before the first run
v = 2.0  # µm/s
W = 1.0  # µm
DR = 0.4  # 1/s
DT = W**2 * DR / 4  # µm²/s, point-node thermal relation
N = 10_000  # particles
h = 0.025  # s
T = 5.0  # s
tc = 1.25  # s, declared comparison time, D_R t = 0.5
seed = 2027  # Week 4 used 2026 -> distinct seed


def simulate(v, omega0, DT, DR, h, T, N, seed):
    """x, y, theta [i, p] of particle p at t[i]; all start at the origin facing +x"""
    steps = round(T / h)
    assert abs(steps * h - T) < 1e-9, f"{T} s is not a whole number of {h} s steps"
    t = h * np.arange(steps + 1)
    rng = np.random.default_rng(seed)
    x = np.zeros((steps + 1, N))
    y = np.zeros((steps + 1, N))
    theta = np.zeros((steps + 1, N))
    for i in range(steps):
        xi = rng.standard_normal(
            (3, N)
        )  # rows x, y, theta; fresh per particle, component + step
        # NB position uses the OLD heading theta[i], not theta[i + 1]
        x[i + 1] = x[i] + v * np.cos(theta[i]) * h + np.sqrt(2 * DT * h) * xi[0]
        y[i + 1] = y[i] + v * np.sin(theta[i]) * h + np.sqrt(2 * DT * h) * xi[1]
        theta[i + 1] = theta[i] + omega0 * h + np.sqrt(2 * DR * h) * xi[2]
    return t, x, y, theta


# Week 2's forward Euler (trajectory.py), one vehicle in the uniform field.
# Copied in, not imported: importing trajectory.py would rerun Week 2 and redraw its figure
def euler(h, T, v, omega0, Cw=1, W=1.0):
    steps = round(T / h)
    r = np.zeros((steps + 1, 2))
    theta = np.zeros(steps + 1)
    for i in range(steps):
        e = np.array([np.cos(theta[i]), np.sin(theta[i])])
        vL = vR = v  # same reading at both nodes, wherever they sit
        r[i + 1] = r[i] + h * ((vL + vR) / 2 * e)
        theta[i + 1] = theta[i] + h * (omega0 + Cw * (vR - vL) / W)
    return r, theta


# %% orientation memory: Omega0 = 0, both noises on
t, x, y, theta = simulate(v, 0.0, DT, DR, h, T, N, seed)
c = np.cos(theta - theta[0])  # one cosine per particle per time
C = c.mean(axis=1)
se = c.std(axis=1, ddof=1) / np.sqrt(N)
pred = np.exp(-DR * t)
ic = round(tc / h)
z = (C[ic] - pred[ic]) / se[ic]
# spread of cos(dtheta) for dtheta ~ N(0, 2 D_R t): var = (1 + e^(-4 D_R t))/2 - e^(-2 D_R t)
se_gauss = np.sqrt((1 + np.exp(-4 * DR * tc)) / 2 - np.exp(-2 * DR * tc)) / np.sqrt(N)

print("noisy active motion in a uniform field, Omega0 = 0")
print(
    f"  v = {v:g} µm/s, W = {W:g} µm, D_R = {DR:g} 1/s -> D_T = W² D_R / 4 = {DT:g} µm²/s"
)
print(
    f"  N = {N:,} particles from the origin facing +x, h = {h:g} s, {len(t) - 1} steps to {T:g} s, seed {seed}"
)
print(
    f"  step sd: sqrt(2 D_T h) = {np.sqrt(2 * DT * h):.6f} µm per coordinate, "
    f"sqrt(2 D_R h) = {np.sqrt(2 * DR * h):.6f} rad"
)
print()

print(
    f"orientation memory at the declared time t = {t[ic]:g} s (D_R t = {DR * t[ic]:g})"
)
print("  C(t) = <cos(theta(t) - theta(0))>, average of per-particle cosines")
print(f"  prediction exp(-D_R t)  {pred[ic]:.5f}")
print(f"  estimate                {C[ic]:.5f}")
print(f"  discrepancy             {C[ic] - pred[ic]:+.5f}  (estimate - prediction)")
print(
    f"  SE                      {se[ic]:.5f}  (sample sd of per-particle cosines / sqrt(N); "
    f"Gaussian theory {se_gauss:.5f})"
)
print(
    f"  z                       {z:+.2f}  -> {'inside' if abs(z) < 1.96 else 'OUTSIDE'} "
    "the 95% interval estimate ± 1.96 SE"
)
print()

print(
    "C(t) at whole seconds, pointwise (same trajectories -> correlated, not independent tests)"
)
print(
    f"  {'t (s)':>6}{'D_R t':>7}{'exp(-D_R t)':>13}{'C estimate':>12}{'SE':>9}{'z':>8}"
)
for sec in (1, 2, 3, 4, 5):
    i = round(sec / h)
    print(
        f"  {t[i]:6g}{DR * t[i]:7.1f}{pred[i]:13.5f}{C[i]:12.5f}{se[i]:9.5f}{(C[i] - pred[i]) / se[i]:8.2f}"
    )
print()

# %% noise off: Week 2 settings, one particle, compared step by step w/ Week 2's Euler
hs = 0.04 / 2.0 ** np.arange(8)  # Week 2 step sizes, 0.04 s halved 7 times
omega, tend = 0.8, 8.0
# exact circle at 8 s from the origin, heading +x (half-angle form of 1 - cos)
xe = v * np.sin(omega * tend) / omega
ye = 2 * v * np.sin(omega * tend / 2) ** 2 / omega
diff = {}  # (Omega0, h) -> largest |position diff| (µm), |heading diff| (rad) over all steps
line_err = 0.0  # straight run vs x = v t, y = 0, theta = 0
end_err, heading_err = [], []  # circle at 8 s vs exact
for w0 in (0.0, omega):
    for h2 in hs:
        t2, x2, y2, th2 = simulate(v, w0, 0.0, 0.0, h2, tend, 1, seed)
        r_w2, th_w2 = euler(h2, tend, v, w0)
        diff[w0, h2] = (
            np.max(np.hypot(x2[:, 0] - r_w2[:, 0], y2[:, 0] - r_w2[:, 1])),
            np.max(np.abs(th2[:, 0] - th_w2)),
        )
        if w0 == 0:
            line_err = max(
                line_err,
                np.max(np.abs(x2[:, 0] - v * t2)),
                np.max(np.abs(y2[:, 0])),
                np.max(np.abs(th2[:, 0])),
            )
        else:
            end_err.append(np.hypot(x2[-1, 0] - xe, y2[-1, 0] - ye))
            heading_err.append(th2[-1, 0] - omega * tend)
end_err = np.array(end_err)

print(
    f"noise off (D_T = D_R = 0), one particle, Week 2 settings: v = {v:g} µm/s, 0-{tend:g} s"
)
print(
    "  vs Week 2's forward Euler (trajectory.py, re-entered here): largest difference over every step"
)
print(
    f"  straight run Omega0 = 0, and circle Omega0 = +{omega:g} rad/s, checked vs the exact circle separately"
)
print(
    f"  {'h (s)':>10}{'steps':>7}{'straight dr (µm)':>18}{'dtheta (rad)':>14}"
    f"{'circle dr (µm)':>16}{'dtheta (rad)':>14}{'circle error at 8 s (µm)':>26}{'ratio':>7}"
    f"{'heading err (rad)':>19}"
)
for j, h2 in enumerate(hs):
    ratio = f"{end_err[j - 1] / end_err[j]:7.3f}" if j else " " * 7
    print(
        f"  {h2:10.7f}{round(tend / h2):7d}{diff[0.0, h2][0]:18.1e}{diff[0.0, h2][1]:14.1e}"
        f"{diff[omega, h2][0]:16.1e}{diff[omega, h2][1]:14.1e}{end_err[j]:26.3e}{ratio}"
        f"{heading_err[j]:19.1e}"
    )
print(
    f"  straight run vs x = v t, y = 0, theta = 0: largest |error| over all h + steps = {line_err:.1e}"
)
print(
    "  circle error at 8 s = Euler's own finite-step error, compare trajectory_output.txt"
)
print()

# %% Week 6: position update vs continuous time, mean forward displacement at T, Omega0 = 0
# continuous: E[x(T)] = v (1 - e^(-D_R T)) / D_R
# update uses theta[i] (step start), theta[i] ~ N(0, 2 D_R i h) exactly -> E[cos theta[i]] = e^(-D_R i h)
# -> E[x_h(T)] = v h sum_i e^(-D_R i h), left-endpoint sum, overshoot ~ D_R h / 2
# fixed before the first run: T, step sizes, N = 10^6 per h, |z| < 1.96 pointwise
hs3 = (
    1.25,
    0.2,
    0.1,
    0.05,
    0.025,
)  # s, all reach T exactly; 1.25 s = coarse stress case
N3, batch = (
    1_000_000,
    20_000,
)  # batches <- simulate keeps every step, ~100 MB at 200 steps
x_cont = v * (1 - np.exp(-DR * T)) / DR
left = {h3: v * h3 * (1 - np.exp(-DR * T)) / (1 - np.exp(-DR * h3)) for h3 in hs3}
# seed 2028, distinct from Weeks 4-5; spawn -> NumPy's independent child streams, one per h + batch
xT = {}  # h -> x(T) of all N3 particles, separate ensemble per h
for h3, ss in zip(hs3, np.random.SeedSequence(2028).spawn(len(hs3))):
    parts = []
    for b in ss.spawn(N3 // batch):
        _, xb, _, _ = simulate(v, 0.0, DT, DR, h3, T, batch, b)
        parts.append(
            xb[-1].copy()
        )  # copy, not view -> batch's full x history can be freed
    xT[h3] = np.concatenate(parts)

print(
    f"mean forward displacement at T = {T:g} s, Omega0 = 0, both noises on, same v, D_T, D_R"
)
print(
    f"  continuous time:        E[x(T)]   = v (1 - exp(-D_R T)) / D_R = {x_cont:.5f} µm"
)
print(
    "  heading at step start:  E[x_h(T)] = v h (1 - exp(-D_R T)) / (1 - exp(-D_R h)), left-endpoint sum"
)
print(
    "  bias = left sum - continuous; SE = sample sd of x(T) / sqrt(N); each row an independent ensemble"
)
print(
    f"  {'h (s)':>7}{'steps':>7}{'N':>11}{'seed':>6}{'left sum (µm)':>15}{'bias (µm)':>11}{'bias (%)':>10}"
    f"{'mean x (µm)':>13}{'SE (µm)':>10}{'mean - continuous':>19}{'z vs continuous':>17}{'z vs left sum':>15}"
)
z_left = []
rows = [(h, N, seed, x[-1])] + [
    (h3, N3, 2028, xT[h3]) for h3 in hs3
]  # first row = Week 5's own run
for h3, n3, s3, xs in rows:
    m = xs.mean()
    se3 = xs.std(ddof=1) / np.sqrt(n3)
    z_left.append((m - left[h3]) / se3)
    print(
        f"  {h3:7g}{round(T / h3):7d}{n3:11,d}{s3:6d}{left[h3]:15.5f}{left[h3] - x_cont:11.5f}"
        f"{100 * (left[h3] / x_cont - 1):10.3f}{m:13.5f}{se3:10.5f}{m - x_cont:+19.5f}"
        f"{(m - x_cont) / se3:+17.2f}{z_left[-1]:+15.2f}"
    )
print(
    "  first row: Week 5's N = 10,000 ensemble above; 2028 rows: child streams of SeedSequence(2028)"
)
print()

bias = left[h] - x_cont
print(
    f"SE vs ensemble size, h = {h:g} s, first N particles of the N = {N3:,} ensemble (nested, not independent)"
)
print(
    f"  {'N':>11}{'mean x (µm)':>13}{'SE (µm)':>10}{'SE sqrt(N) (µm)':>17}{'bias / SE':>11}"
)
for n3 in (1_000, 10_000, 100_000, N3):
    xs = xT[h][:n3]
    se3 = xs.std(ddof=1) / np.sqrt(n3)
    print(
        f"  {n3:11,d}{xs.mean():13.5f}{se3:10.5f}{se3 * np.sqrt(n3):17.3f}{bias / se3:11.2f}"
    )
print(f"  bias = {bias:.5f} µm; SE ∝ 1/sqrt(N) -> bias/SE grows as sqrt(N)")
print()

# %% checks
# values worked by hand in the brief
assert np.isclose(DT, 0.1, rtol=0, atol=1e-15)
assert abs(t[ic] - tc) < 1e-12, "comparison time not on the grid"
assert np.isclose(pred[ic], 0.60653, rtol=0, atol=5e-6)

# noise off -> Week 2's Euler to rounding, every h + step, positions + headings
assert max(max(d) for d in diff.values()) < 1e-12, (
    "noise-off run differs from Week 2 Euler"
)
assert line_err < 1e-9, (
    "noise-off straight run leaves the line"
)  # rounding builds over 25,600 steps
# circle: constant turning rate -> heading exact to rounding, position keeps first-order error
assert np.all(np.abs(heading_err) < 1e-9)
assert np.allclose(end_err[:-1] / end_err[1:], 2, rtol=0, atol=0.01), (
    "circle error not first order"
)

# bug guard only, e.g. sqrt(D_R h) for sqrt(2 D_R h) -> C(1.25 s) = 0.779, z ~ +38
assert abs(z) < 5, "C(1.25 s) > 5 SE from exp(-D_R t)"

# Week 6 hand values: E[x(5 s)] + 0.50% overshoot at h = 0.025 s
assert np.isclose(x_cont, 4.32332, rtol=0, atol=5e-6)
assert np.isclose(left[0.025] / x_cont - 1, 0.0050083, rtol=0, atol=5e-8)
# bug guard only, e.g. theta[i + 1] for theta[i] -> right-endpoint sum, 0.043 µm low at h = 0.025 s (~11 SE)
assert np.all(np.abs(z_left) < 5), "mean x(T) > 5 SE from the left-endpoint sum"

print("all checks passed")
print()

# %% figure
os.makedirs("figures", exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
blue, ink = "#2a78d6", "#52514e"
grid = {"which": "major", "color": "#e6e5e0", "lw": 0.8}
lo, hi = C - 1.96 * se, C + 1.96 * se
shown = 20  # sample paths in (a)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

# (a) a few paths from the same ensemble
for p in range(shown):
    ax1.plot(
        x[:, p],
        y[:, p],
        color=blue,
        lw=1,
        alpha=0.7,
        label="Simulated path" if p == 0 else None,
    )
ax1.plot(
    x[-1, :shown],
    y[-1, :shown],
    "o",
    color=blue,
    ms=4,
    mec="white",
    mew=0.8,
    label=f"Position at $t$ = {T:g} s",
)
ax1.plot([0, v * T], [0, 0], "--", color=ink, lw=1.2, label="Noise-free path")
ax1.plot(0, 0, "o", color=ink, ms=5, zorder=3)
ax1.set_aspect("equal", adjustable="datalim")
ax1.set(xlabel="$x$ (µm)", ylabel="$y$ (µm)")
ax1.set_title(
    f"(a) {shown} of {N:,} paths, 0–{T:g} s, start at origin facing $+x$\n"
    rf"$v$ = {v:g} µm/s, $D_R$ = {DR:g} s$^{{-1}}$, $D_T$ = {DT:g} µm²/s, $\Omega_0$ = 0"
)
ax1.grid(True, **grid)
ax1.legend(frameon=False, loc="best")

# (b) correlation + prediction
ax2.fill_between(
    t, lo, hi, color=blue, alpha=0.25, lw=0, label="Pointwise 95% interval (±1.96 SE)"
)
ax2.plot(t, C, color=blue, lw=1.8, label=f"Simulation, $N$ = {N:,}")
ax2.plot(t, pred, "--", color=ink, lw=1.2, label=r"Prediction $e^{-D_R t}$")
ax2.errorbar(
    t[ic],
    C[ic],
    yerr=1.96 * se[ic],
    fmt="o",
    color=blue,
    ms=7,
    mec="white",
    mew=1.2,
    capsize=3,
    zorder=3,
    label=rf"Declared comparison, $t$ = {t[ic]:g} s",
)
ax2.set(
    xlabel="Time $t$ (s)",
    ylabel=r"Orientation correlation $C(t) = \langle\cos[\theta(t)-\theta(0)]\rangle$",
    xlim=(0, 5.2),
    ylim=(0, 1.05),
)
ax2.set_title(
    "(b) Orientation correlation vs prediction\n"
    rf"$h$ = {h:g} s, seed {seed}; band narrow at this scale, magnified in (c)"
)
ax2.grid(True, **grid)
ax2.legend(frameon=False, loc="upper right")

# (c) same data as a deviation from the prediction
ax3.fill_between(
    t,
    lo - pred,
    hi - pred,
    color=blue,
    alpha=0.25,
    lw=0,
    label="Pointwise 95% interval (±1.96 SE)",
)
ax3.plot(t, C - pred, color=blue, lw=1.8, label="Simulation minus prediction")
ax3.axhline(0, color=ink, ls="--", lw=1.2, label="Prediction (zero deviation)")
ax3.errorbar(
    t[ic],
    C[ic] - pred[ic],
    yerr=1.96 * se[ic],
    fmt="o",
    color=blue,
    ms=7,
    mec="white",
    mew=1.2,
    capsize=3,
    zorder=3,
    label=rf"Declared comparison, $t$ = {t[ic]:g} s: ${C[ic] - pred[ic]:+.4f} \pm {1.96 * se[ic]:.4f}$",
)
ax3.set(
    xlabel="Time $t$ (s)",
    ylabel=r"$C(t) - e^{-D_R t}$",
    xlim=(0, 5.2),
    ylim=(-0.045, 0.03),
)
ax3.set_title(
    "(c) Simulation minus prediction, same ensemble\n"
    "Times share trajectories, so deviations are correlated over time"
)
ax3.grid(True, **grid)
ax3.legend(frameon=False, loc="lower left")

fig.savefig("figures/active_noise.png")
print("saved figures/active_noise.png")
