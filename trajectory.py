"""week 2, forward Euler trajectories for the two-node vehicle (Module 3 material)
euler is benchmarked against the exact uniform-field
circle at a fixed final time of 8 s. Second, parallel rays in the parabolic field are
followed to their first centerline crossing and compared with the near-axis prediction
(pi/2) sqrt(v*/(2k)), where v* = vmin + k W^2/4.

The finite-node model and conventions are the same as in week1.py. They are re-entered
here rather than imported, because importing week1.py would rerun its checks and redraw
its figures. Units are µm, s and rad. Values are illustrative, not measured, and there
is no noise.
"""

import itertools
import os

import matplotlib.pyplot as plt
import numpy as np


# %% Model and solver
def rates(x, y, theta, field, Cw, W, omega0):
    """Return the center velocity and turning rate from the two node readings."""
    e = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-np.sin(theta), np.cos(theta)])
    rL = np.array([x, y]) + W / 2 * n
    rR = np.array([x, y]) - W / 2 * n
    vL = field(rL[0], rL[1])
    vR = field(rR[0], rR[1])
    rdot = (vL + vR) / 2 * e
    thetadot = omega0 + Cw * (vR - vL) / W
    return rdot, thetadot


def euler(r0, theta0, h, tend, field, Cw=1, W=1.0, omega0=0.0):
    steps = round(tend / h)
    assert abs(steps * h - tend) < 1e-9, (
        f"{tend} s is not a whole number of {h} s steps"
    )
    t = h * np.arange(steps + 1)
    r = np.zeros((steps + 1, 2))  # Row i holds (x, y) at t[i].
    theta = np.zeros(steps + 1)
    r[0], theta[0] = r0, theta0
    for i in range(steps):
        # Both rates come from the old state i, before either update.
        rdot, thetadot = rates(r[i, 0], r[i, 1], theta[i], field, Cw, W, omega0)
        r[i + 1] = r[i] + h * rdot
        theta[i + 1] = theta[i] + h * thetadot
    return t, r, theta


def first_crossing(t, r):
    """Return (time, x) where the path first reaches y = 0. The launch height must be nonzero."""
    y = r[:, 1]
    for i in range(len(y) - 1):
        if y[i] * y[i + 1] <= 0:
            # Euler moves in a straight line within a step, so y is linear in it.
            # s is the fraction of the step at which y reaches 0.
            s = y[i] / (y[i] - y[i + 1])
            return t[i] + s * (t[i + 1] - t[i]), r[i, 0] + s * (r[i + 1, 0] - r[i, 0])
    return None


# Both parts use 0.04 s halved 7 times, down to 0.0003125 s.
hs = 0.04 / 2.0 ** np.arange(8)

# %% Rates against the Module 1 snapshot values
vmin, k, W = 2.0, 0.15, 1.0


def lens_field(x, y):
    return vmin + k * y**2


rdot, thetadot = rates(0.0, 1.5, 0.0, lens_field, 1, W, 0.0)
assert np.allclose(rdot, (2.375, 0), rtol=0, atol=1e-12), "0 deg velocity"
assert np.isclose(thetadot, -0.45, rtol=0, atol=1e-12), "0 deg turning rate"
rdot, thetadot = rates(0.0, 1.5, np.radians(20), lens_field, 1, W, 0.0)
assert np.isclose(np.hypot(rdot[0], rdot[1]), 2.370613, rtol=0, atol=1e-6), (
    "20 deg speed"
)
assert np.isclose(thetadot, -0.422862, rtol=0, atol=1e-6), "20 deg turning rate"
rdot, thetadot = rates(0.0, 1.5, 0.0, lens_field, -1, W, 0.0)
assert np.isclose(thetadot, 0.45, rtol=0, atol=1e-12), "crossed wiring turning rate"

# %% Benchmark: with a uniform field and intrinsic rotation, the exact path is a circle
v, omega, tend = 2.0, 0.8, 8.0


def uniform_field(x, y):
    return v


def circle(t):
    """Exact path from the origin with initial heading +x, using the half-angle form of 1 - cos."""
    return np.column_stack(
        [v * np.sin(omega * t) / omega, 2 * v * np.sin(omega * t / 2) ** 2 / omega]
    )


exact_end = circle(np.array([tend]))[0]
dist = np.hypot(
    exact_end[0], exact_end[1]
)  # Straight-line distance from the start at 8 s.

end_err, path_err, heading_err = [], [], []
for h in hs:
    t, r, theta = euler((0.0, 0.0), 0.0, h, tend, uniform_field, omega0=omega)
    gap = r - circle(t)  # Euler minus exact, at every sample time.
    end_err.append(np.hypot(gap[-1, 0], gap[-1, 1]))
    path_err.append(np.max(np.hypot(gap[:, 0], gap[:, 1])))
    heading_err.append(theta[-1] - omega * tend)
end_err, path_err = np.array(end_err), np.array(path_err)

print("benchmark: Euler against the exact circle, v = 2 µm/s, omega = 0.8 rad/s")
print(
    f"  exact position at {tend:g} s: ({exact_end[0]:.6f}, {exact_end[1]:.6f}) µm, "
    f"{dist:.5f} µm from the start"
)
print(
    f"  {'h (s)':>10}{'steps':>7}{'error at 8 s (µm)':>19}{'ratio':>7}"
    f"{'(omega h/2)*dist':>18}{'largest 0-8 s (µm)':>20}{'heading err (rad)':>19}"
)
for j, h in enumerate(hs):
    ratio = f"{end_err[j - 1] / end_err[j]:7.3f}" if j else " " * 7
    print(
        f"  {h:10.7f}{round(tend / h):7d}{end_err[j]:19.3e}{ratio}"
        f"{omega * h / 2 * dist:18.3e}{path_err[j]:20.3e}{heading_err[j]:19.1e}"
    )
print()

# Without rotation every step points the right way, so the line is reproduced.
t, r, theta = euler((0.0, 0.0), 0.0, hs[0], tend, uniform_field)
assert np.allclose(r[-1], (16, 0), rtol=0, atol=1e-12), "straight path at 8 s"
# The turning rate is constant, so the heading is exact apart from rounding.
assert np.allclose(heading_err, 0, rtol=0, atol=1e-9), "heading at 8 s"
# First order: halving h halves the endpoint error.
assert np.allclose(end_err[:-1] / end_err[1:], 2, rtol=0, atol=0.01), (
    "error ratio under halving"
)
# Each step follows the heading at its start, which lags the step's mean direction by omega h/2.
# To first order the whole path rotates about the start, so the error is (omega h/2) times the
# distance from it.
assert np.allclose(end_err / (omega * hs / 2 * dist), 1, rtol=0, atol=1e-3), (
    "endpoint error vs lag"
)
assert np.allclose(path_err / (omega * hs / 2 * 2 * v / omega), 1, rtol=0, atol=1e-3), (
    "largest error vs lag"
)

# %% Lens: parallel rays from small offsets, straight wiring, Omega0 = 0, no noise
vstar = vmin + k * W**2 / 4  # Node-averaged speed on the centerline.
focus = np.pi / 2 * np.sqrt(vstar / (2 * k))
focus_center = (
    np.pi / 2 * np.sqrt(vmin / (2 * k))
)  # The same formula with the center-sampled speed.
offsets = [0.025, 0.05, 0.1, 0.2, 0.4]
tlens = 3.0  # The first crossing comes at about 2 s.

hits = {}  # Maps (launch height, h) to (time, x) of the first crossing.
paths = {}  # Maps launch height to the path at the finest h, for the figure.
for y0 in offsets + [-y for y in offsets]:
    for h in hs:
        t, r, theta = euler((0.0, y0), 0.0, h, tlens, lens_field)
        hit = first_crossing(t, r)
        assert hit is not None, f"no crossing within {tlens:g} s from y0 = {y0}"
        hits[y0, h] = hit
    paths[y0] = r

fine = hs[-1]
print(
    "lens: first centerline crossing, launched parallel at x = 0, Cw = +1, "
    f"W = {W:g} µm, vmin = {vmin:g} µm/s, k = {k:g} /(µm s)"
)
print(
    f"  near-axis prediction {focus:.4f} µm (v* = {vstar:g} µm/s), "
    f"{focus / vstar:.4f} s; center sampling would give {focus_center:.4f} µm"
)
print(
    "  crossing x minus the finest-step value, as h halves (µm); "
    "how much refining h changes the answer"
)
print(f"  {'|y0| (µm)':>10}" + "".join(f"{h:>11.6f}" for h in hs[:-1]))
for y0 in offsets:
    print(
        f"  {y0:10.3f}"
        + "".join(f"{hits[y0, h][1] - hits[y0, fine][1]:11.2e}" for h in hs[:-1])
    )
print(f"  crossing at h = {fine:g} s, compared with the prediction")
print(
    f"  {'|y0| (µm)':>10}{'x cross (µm)':>14}{'t cross (s)':>13}{'last halving (µm)':>19}"
    f"{'x - prediction (µm)':>21}{'/ y0^2 (1/µm)':>15}"
)
for y0 in offsets:
    x = hits[y0, fine][1]
    last = x - hits[y0, hs[-2]][1]
    print(
        f"  {y0:10.3f}{x:14.7f}{hits[y0, fine][0]:13.5f}{last:19.1e}"
        f"{x - focus:21.2e}{(x - focus) / y0**2:15.4f}"
    )
print("  offsets of either sign give the same crossing (mirror symmetry, checked)")
print()

# Mirror symmetry: the ray below the axis is the reflection of the ray above.
for y0 in offsets:
    for h in hs:
        assert np.allclose(hits[-y0, h], hits[y0, h], rtol=0, atol=1e-12), (
            f"mirror broken, y0 = {y0}, h = {h}"
        )
# Refining h settles the crossing far below the size of the offset effect.
for y0 in offsets:
    assert abs(hits[y0, fine][1] - hits[y0, hs[-2]][1]) < 1e-5, (
        f"crossing not settled at y0 = {y0}"
    )
# A smaller offset moves the crossing steadily toward the near-axis prediction.
miss = [abs(hits[y0, fine][1] - focus) for y0 in offsets]
assert all(a < b for a, b in itertools.pairwise(miss)), (
    "crossing does not approach the prediction"
)
assert miss[0] < 1e-4, "smallest offset misses the prediction"

print("all checks passed")
print()

# %% Figure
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
blue, orange, rule, ink = "#2a78d6", "#eb6834", "#9a9890", "#52514e"
blues = ["#a9cbf2", "#5d9be3", "#1d4f91"]  # Coarse to fine step.

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

# Panel (a): benchmark errors against step size.
ax1.loglog(hs, path_err, "o-", color=orange, lw=2, ms=6, label="Largest error, 0–8 s")
ax1.loglog(hs, end_err, "o-", color=blue, lw=2, ms=6, label="Error at 8 s")
ax1.set(xlabel="Time step $h$ (s)", ylabel="Distance from exact position (µm)")
ax1.set_title(
    "(a) Euler vs exact circle, $v$ = 2 µm/s, $\\omega$ = 0.8 rad/s\n"
    "Both errors halve when $h$ halves (first order)"
)
ax1.grid(True, which="major", color="#e6e5e0", lw=0.8)
ax1.legend(frameon=False, loc="lower right")

# Panel (b): rays at the finest step.
for y0, r in paths.items():
    ax2.plot(r[:, 0], r[:, 1], color=blue, lw=1.3)
    xc = hits[y0, fine][1]
    ax2.plot(xc, 0, "o", color=blue, ms=4, mec="white", mew=0.8, zorder=3)
ax2.axhline(0, color=rule, lw=1)
ax2.axvline(focus, color=ink, lw=1, ls="--")
ax2.text(
    focus + 0.08, 0.38, f"Near-axis prediction\n{focus:.4f} µm", color=ink, va="top"
)
ax2.set(xlim=(0, 6.2), ylim=(-0.45, 0.45), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
ax2.set_title(
    "(b) Rays launched parallel at $|y_0|$ = 0.025–0.4 µm\n"
    f"Parabolic field, straight wiring, $h$ = {fine:g} s. Vertical scale exaggerated."
)

# Panel (c): crossing minus prediction against offset squared, for three step sizes.
for h, c in zip((hs[0], hs[2], fine), blues):
    dev = [(hits[y0, h][1] - focus) * 1000 for y0 in offsets]
    ax3.plot(np.square(offsets), dev, "o-", color=c, lw=2, ms=6, label=f"$h$ = {h:g} s")
ax3.axhline(0, color=rule, lw=1)
ax3.annotate(
    "Near-axis prediction",
    xy=(0, 0),
    xytext=(0.02, -1.1),
    va="center",
    arrowprops={"arrowstyle": "-", "color": rule, "lw": 1, "shrinkB": 4},
    color=ink,
)
ax3.text(
    0.003,
    7.8,
    f"Center sampling predicts {(focus - focus_center) * 1000:.1f} nm shorter,\n"
    "far below this scale",
    color=ink,
    va="top",
)
ax3.set(
    xlabel="Launch offset squared $y_0^2$ (µm²)",
    ylabel="Crossing distance minus prediction (nm)",
    ylim=(-2.6, 8.2),
)
ax3.set_title(
    "(c) Shrinking the offset approaches the prediction;\n"
    "refining $h$ shifts each point only slightly"
)
ax3.legend(frameon=False, loc="lower right")

fig.savefig("figures/euler_lens.png")
print("wrote figures/euler_lens.png")
