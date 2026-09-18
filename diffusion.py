"""week 4 2D translational diffusion from independent Gaussian steps
No propulsion, rotation or boundary, so only position evolves. Every particle
starts at the origin, and each step adds sqrt(2 D_T h) (xi_x, xi_y) with fresh standard
normals for every particle, coordinate and step. The ensemble MSD is compared with
4 D_T t, the coordinate means with 0 and the coordinate variances with 2 D_T t.

units: µm and s. Parameter values are illustrative, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% parameters, set before the first run
W = 1.0  # µm
DR = 0.4  # 1/s, only used to set D_T (no angle here)
DT = W**2 * DR / 4  # µm²/s, point-node thermal relation
N = 10_000  # particles
h = 0.02  # s
T = 5.0  # s, the run ends at the declared comparison time
seed = 2026


def diffuse(DT, h, T, N, seed):
    """Return t and r, where r[i, p] is (x, y) of particle p at t[i]. All start at the origin."""
    steps = round(T / h)
    assert abs(steps * h - T) < 1e-9, f"{T} s is not a whole number of {h} s steps"
    t = h * np.arange(steps + 1)
    rng = np.random.default_rng(seed)
    r = np.zeros((steps + 1, N, 2))
    for i in range(steps):
        # fresh draws each step, independent across particles and coordinates
        xi = rng.standard_normal((N, 2))
        r[i + 1] = r[i] + np.sqrt(2 * DT * h) * xi
    return t, r


# %% ensemble statistics
t, r = diffuse(DT, h, T, N, seed)
x, y = r[:, :, 0], r[:, :, 1]
sq = x**2 + y**2  # per particle, at every time
msd = sq.mean(axis=1)
se = sq.std(axis=1, ddof=1) / np.sqrt(N)
pred = 4 * DT * t

# rows at T: (label, prediction, estimate, SE)
# SE is the sample sd of the per-particle values divided by sqrt(N)
rows = [("MSD (µm²)", pred[-1], msd[-1], se[-1])]
for name, c in (("x", x[-1]), ("y", y[-1])):
    rows.append((f"mean {name} (µm)", 0.0, c.mean(), c.std(ddof=1) / np.sqrt(N)))
for name, c in (("x", x[-1]), ("y", y[-1])):
    # here the per-particle value is the squared deviation from the sample mean, as in the MSD row
    d = (c - c.mean()) ** 2
    rows.append(
        (f"var {name} (µm²)", 2 * DT * t[-1], c.var(ddof=1), d.std(ddof=1) / np.sqrt(N))
    )
z = np.array([(est - p) / s for _, p, est, s in rows])

print("pure 2D translational diffusion: no propulsion, no rotation, no boundaries")
print(f"  W = {W:g} µm, reference D_R = {DR:g} 1/s -> D_T = W² D_R / 4 = {DT:g} µm²/s")
print(
    f"  N = {N:,} particles from the origin, h = {h:g} s, {len(t) - 1} steps to {T:g} s, seed {seed}"
)
print(f"  step sd per coordinate sqrt(2 D_T h) = {np.sqrt(2 * DT * h):.6f} µm")
print()

print(f"at the declared comparison time t = {t[-1]:g} s")
print(
    f"  {'':<15}{'prediction':>11}{'estimate':>11}{'SE':>9}{'z':>8}  inside 95% interval"
)
for (label, p, est, s), zi in zip(rows, z):
    print(
        f"  {label:<15}{p:11.4f}{est:11.4f}{s:9.4f}{zi:8.2f}  {'yes' if abs(zi) < 1.96 else 'NO'}"
    )
print("  z = (estimate - prediction) / SE; 95% interval = estimate ± 1.96 SE")
print(
    "  per-particle values: x² + y² (MSD), x or y (means), squared deviation from mean (variances)"
)
print()

print(
    "MSD at whole seconds, pointwise (same trajectories -> correlated, not independent tests)"
)
print(f"  {'t (s)':>6}{'4 D_T t (µm²)':>15}{'MSD (µm²)':>12}{'SE (µm²)':>10}{'z':>8}")
for sec in (1, 2, 3, 4, 5):
    i = round(sec / h)
    print(
        f"  {t[i]:6g}{pred[i]:15.4f}{msd[i]:12.4f}{se[i]:10.4f}{(msd[i] - pred[i]) / se[i]:8.2f}"
    )
print()

# control with D_T = 0: same seed and draws, zero step size
_, r0 = diffuse(0.0, h, T, N, seed)
print(
    f"D_T = 0 control: largest |x| or |y| over all particles + times = {np.abs(r0).max():g} µm"
)
print()

# %% checks
# hand values from the brief
assert np.isclose(DT, 0.1, rtol=0, atol=1e-15)
assert np.isclose(pred[-1], 2.0, rtol=0, atol=1e-12)
assert np.isclose(rows[3][1], 1.0, rtol=0, atol=1e-12)  # var x prediction is 2 D_T t

assert np.all(r0 == 0), "D_T = 0 moved a particle"

# loose guard against gross bugs (a missing factor 2 gives z near -50)
# the real agreement test is the printed z and 95% column
assert np.all(np.abs(z) < 5), "estimate > 5 SE from prediction"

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
lo, hi = msd - 1.96 * se, msd + 1.96 * se

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")

# (a) MSD and prediction
ax1.fill_between(
    t, lo, hi, color=blue, alpha=0.25, lw=0, label="Pointwise 95% interval (±1.96 SE)"
)
ax1.plot(t, msd, color=blue, lw=1.8, label=f"Simulation, $N$ = {N:,}")
ax1.plot(t, pred, "--", color=ink, lw=1.2, label=r"Prediction $4 D_T t$")
ax1.set(
    xlabel="Time $t$ (s)",
    ylabel=r"Mean squared displacement $\langle x^2 + y^2 \rangle$ (µm²)",
    xlim=(0, 5.2),
    ylim=(0, None),
)
ax1.set_title(
    "(a) Mean squared displacement, pure translational diffusion\n"
    rf"$D_T$ = {DT:g} µm²/s, $h$ = {h:g} s, seed {seed}, all particles start at the origin"
)
ax1.grid(True, **grid)
ax1.legend(frameon=False, loc="upper left")

# (b) plotted as a deviation so the band is visible
ax2.fill_between(
    t,
    lo - pred,
    hi - pred,
    color=blue,
    alpha=0.25,
    lw=0,
    label="Pointwise 95% interval (±1.96 SE)",
)
ax2.plot(t, msd - pred, color=blue, lw=1.8, label="Simulation minus prediction")
ax2.axhline(0, color=ink, ls="--", lw=1.2, label="Prediction (zero deviation)")
ax2.errorbar(
    t[-1],
    msd[-1] - pred[-1],
    yerr=1.96 * se[-1],
    fmt="o",
    color=blue,
    ms=7,
    mec="white",
    mew=1.2,
    capsize=3,
    zorder=3,
    label=rf"Declared comparison, $t$ = {t[-1]:g} s: ${msd[-1] - pred[-1]:+.4f} \pm {1.96 * se[-1]:.4f}$ µm²",
)
ax2.set(
    xlabel="Time $t$ (s)",
    ylabel=r"$\langle x^2 + y^2 \rangle - 4 D_T t$ (µm²)",
    xlim=(0, 5.2),
)
ax2.set_title(
    "(b) Simulation minus prediction, same ensemble\n"
    "Times share trajectories, so deviations are correlated over time"
)
ax2.grid(True, **grid)
ax2.legend(frameon=False, loc="lower left")

fig.savefig("figures/diffusion.png")
print("saved figures/diffusion.png")
