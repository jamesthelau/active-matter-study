"""week 12, where is a finite parallel beam narrowest in the parabolic field, and how wide is it there?
Week 2's lens again: v0(y) = vmin + k y², W = 1 µm, straight wiring, Omega0 = 0, exact two-node
readings, no noise. Week 2 followed single rays to their first axis crossing; here a whole beam
leaves x = 0 heading +x and is cut by common planes x = X. Each ray's first forward crossing of a
plane is interpolated on its straight Euler step, and the beam width is the RMS of y about the beam
centroid there.

Beams uniform in launch height over |y0| <= a, a = 1 and 0.1 µm. N rays at the midpoints of N equal
bins, weight 1/N each, stand in for the uniform distribution (midpoint rule).

Units µm, s, rad. Field values illustrative, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% parameters
vmin, k, W = 2.0, 0.15, 1.0  # µm/s, 1/(µm s), µm
h = 0.0025  # s
T = 4.5  # s; slowest ray still passes x = 8 µm
N = 200  # rays per beam
widths = (1.0, 0.1)  # µm, beam half-widths a
X = np.linspace(0, 8, 801)  # µm, planes every 0.01 µm
vstar = vmin + k * W**2 / 4
f0 = np.pi / 2 * np.sqrt(vstar / (2 * k))  # near-axis first crossing, Week 2


def beam(a, n=N, h=h, k=k):
    """Euler for n parallel rays at midpoint heights in [-a, a] -> paths x, y [step, ray]"""
    y = a * (2 * (np.arange(n) + 0.5) / n - 1)
    x, th = np.zeros(n), np.zeros(n)
    xs, ys = [x], [y]
    steps = round(T / h)
    assert abs(steps * h - T) < 1e-9
    for _ in range(steps):
        c, s = np.cos(th), np.sin(th)
        vL = (
            vmin + k * (y + W / 2 * c) ** 2
        )  # left node at y + (W/2) cos th; field depends on y only
        vR = vmin + k * (y - W / 2 * c) ** 2
        x, y, th = (
            x + h * (vL + vR) / 2 * c,
            y + h * (vL + vR) / 2 * s,
            th + h * (vR - vL) / W,
        )
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)


def cut(xs, ys, X):
    """y where each ray first crosses each plane [plane, ray]; nan if the ray never gets there"""
    # x rises on every step (cos th > 0) -> one crossing per plane, linear in x within the step
    assert (np.diff(xs, axis=0) > 0).all(), "a ray turned back"
    return np.array(
        [np.interp(X, xs[:, j], ys[:, j], right=np.nan) for j in range(xs.shape[1])]
    ).T


def width(Y):
    """rays reaching, centroid, RMS width about it, per plane"""
    n = (~np.isnan(Y)).sum(1)
    yc = np.nanmean(Y, 1)
    return n, yc, np.sqrt(np.nanmean((Y - yc[:, None]) ** 2, 1))


def narrowest(xs, ys, dx_end=1e-6):
    """first width minimum on X, then on planes 10x closer within ±1 old spacing, down to dx_end

    assumes the width has one dip within ±1 spacing of each grid minimum; an edge minimum fails"""
    s = width(cut(xs, ys, X))[2]
    i = np.flatnonzero((s[1:-1] < s[:-2]) & (s[1:-1] <= s[2:]))[0] + 1
    dx, xm = X[1] - X[0], X[i]
    rows = [(dx, xm, s[i])]
    while dx > 1.5 * dx_end:
        Xz = xm + dx * np.linspace(-1, 1, 21)
        dx = dx / 10
        s = width(cut(xs, ys, Xz))[2]
        i = np.argmin(s)
        assert 0 < i < 20, "minimum at the edge of the zoom window"
        xm = Xz[i]
        rows.append((dx, xm, s[i]))
    return rows


def crossings(xs, ys):
    """x of each ray's first axis crossing (Week 2's rule, on the straight step)"""
    i = np.argmax(ys[1:] * ys[0] <= 0, axis=0)
    j = np.arange(ys.shape[1])
    f = ys[i, j] / (ys[i, j] - ys[i + 1, j])
    return xs[i, j] + f * (xs[i + 1, j] - xs[i, j])


print("where is a parallel beam narrowest in the parabolic field?")
print(
    f"  v0(y) = {vmin:g} + {k:g} y² µm/s, W = {W:g} µm, straight wiring, Omega0 = 0, no noise; launch at x = 0 heading +x"
)
print(
    f"  beams uniform in y0 over [-a, a], a = {', '.join(f'{a:g}' for a in widths)} µm: {N} rays at bin midpoints, "
    f"weight 1/{N}; h = {h:g} s; planes x = 0..{X[-1]:g} µm every {X[1] - X[0]:g} µm"
)
print(
    f"  near-axis prediction f0 = (pi/2) sqrt(v*/(2k)) = {f0:.6f} µm, v* = vmin + k W²/4 = {vstar:g} µm/s"
)
assert abs(f0 - 4.093625) < 5e-7
print()

# %% the two beams on the common planes
res = {}
for a in widths:
    xs, ys = beam(a)
    n, yc, s = width(cut(xs, ys, X))
    rows = narrowest(xs, ys)
    xc = crossings(xs, ys)
    res[a] = (xs, ys, s, rows)
    s0 = a * np.sqrt((1 - 1 / N**2) / 3)  # midpoint-rule value of a/sqrt(3)
    print(
        f"a = {a:g} µm: launch width {s[0]:.6f} µm (midpoint rule {s0:.6f}, continuous a/sqrt(3) = {a / np.sqrt(3):.6f})"
    )
    print(
        f"  rays reaching each plane: fewest {n.min()}, most {n.max()} of {N}; largest |centroid| {np.abs(yc).max():.1e} µm"
    )
    print(
        f"  axis crossings of single rays: x = {xc.min():.6f} (innermost) to {xc.max():.6f} µm (outermost, "
        f"|y0| = {a * (1 - 1 / N):g})"
    )
    print(f"  {'x (µm)':>8}{'width (µm)':>13}{'/ launch':>10}")
    for x in range(9):
        p = round(x / (X[1] - X[0]))
        print(f"  {X[p]:8g}{s[p]:13.6f}{s[p] / s[0]:10.4f}")
    print("  first width minimum, plane spacing refined around it:")
    print(
        f"  {'spacing (µm)':>13}{'x_min (µm)':>14}{'x_min - f0 (µm)':>17}{'min width (µm)':>16}"
    )
    for dx, xm, sm in rows:
        print(f"  {dx:13g}{xm:14.6f}{xm - f0:17.6f}{sm:16.4e}")
    assert n.min() == N and abs(s[0] - s0) < 1e-12 and np.abs(yc).max() < 1e-12
    print()

xw, sw = res[widths[0]][3][-1][1:]
xn, sn = res[widths[1]][3][-1][1:]
print(
    f"narrowing the launch by {widths[0] / widths[1]:g}x: (x_min - f0) shrinks {(xw - f0) / (xn - f0):.1f}x, "
    f"min width {sw / sn:.0f}x (a², a³: {(widths[0] / widths[1]) ** 2:g}, {(widths[0] / widths[1]) ** 3:g})"
)
print()

# %% check: in a uniform field a parallel beam keeps its launch width
xs, ys = beam(1.0, k=0.0)
n, yc, s = width(cut(xs, ys, X))
print(
    f"check, uniform field (k = 0): rays reaching {n.min()}/{N}; largest |width - launch width| over all planes = "
    f"{np.abs(s - s[0]).max():.1e} µm"
)
assert n.min() == N and np.abs(s - s[0]).max() < 1e-12
print()

# %% refinement: time step, then rays per beam (plane spacing above); each minimum found down to 1e-6 µm spacing
print("refinement; 'change' = minus the last row of its block")
for name, runs in (
    ("h (s)", [(hh, hh, N) for hh in (0.01, 0.005, 0.0025, 0.00125, 0.000625)]),
    ("N rays", [(nn, h, nn) for nn in (50, 100, 200, 400, 800)]),
):
    out = [
        (key, [narrowest(*beam(a, nn, hh))[-1][1:] for a in widths])
        for key, hh, nn in runs
    ]
    print(
        f"  {name:>8}"
        + "".join(
            f"{'a = ' + format(a, 'g') + ' µm: x_min - f0':>27}{'change':>10}{'min width':>12}"
            f"{'change':>9}"
            for a in widths
        )
    )
    for key, r in out:
        print(
            f"  {key:8g}"
            + "".join(
                f"{xm - f0:27.6f}{xm - xb:+10.1e}{sm:12.4e}{(sm - sb) / sb:+9.2%}"
                for (xm, sm), (xb, sb) in zip(r, out[-1][1])
            )
        )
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
ink, grid, light = "#52514e", "#e6e5e0", "#9c9a92"
col = {1.0: "#257de0", 0.1: "#f47230"}
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

# (a) wide beam: every 10th ray, ±1 RMS width about the centroid
xs, ys, s, rows = res[1.0]
for j in range(5, N, 10):
    ax1.plot(xs[:, j], ys[:, j], color=light, lw=0.7)
ax1.fill_between(X, -s, s, color=col[1.0], alpha=0.18, lw=0, label="±1 RMS width")
ax1.axvline(f0, color=ink, lw=0.9, ls="--", label=f"Near-axis $f_0$ = {f0:.4f} µm")
ax1.axvline(
    rows[-1][1], color=col[1.0], lw=1.1, label=f"Width minimum, {rows[-1][1]:.4f} µm"
)
ax1.set(xlim=(0, 8), ylim=(-1.1, 1.1), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
ax1.set_title(
    f"(a) Beam over $|y_0|$ ≤ 1 µm: every 10th of {N} rays\nParabolic field, straight wiring, "
    f"$h$ = {h:g} s"
)
ax1.legend(loc="lower left", fontsize=8, framealpha=0.95)

# (b) width on the 0.01 µm planes, relative to launch
for a in widths:
    s, rows = res[a][2:]
    ax2.semilogy(X, s / s[0], color=col[a], lw=1.4, label=f"$a$ = {a:g} µm")
    ax2.plot(rows[-1][1], rows[-1][2] / s[0], "o", color=col[a], ms=5)
xs, ys = beam(1.0, k=0.0)
s = width(cut(xs, ys, X))[2]
ax2.semilogy(
    X, s / s[0], color=ink, lw=1.0, ls=(0, (3, 2)), label="Uniform field, $a$ = 1 µm"
)
ax2.axvline(f0, color=ink, lw=0.9, ls="--")
ax2.set(
    xlim=(0, 8),
    ylim=(1e-5, 2),
    xlabel="Plane $x$ (µm)",
    ylabel="RMS width / launch width",
)
ax2.grid(True, which="major", color=grid, lw=0.8)
ax2.set_title(
    "(b) Beam width on planes every 0.01 µm\nDots: minima at plane spacing 10$^{-6}$ µm"
)
ax2.legend(loc="lower left", fontsize=8, framealpha=0.95)

# (c) near the minimum, in coordinates that scale out a: shift ∝ a², width ∝ a³ at third order
for a in widths:
    xs, ys, _, rows = res[a]
    Xz = f0 + a**2 * np.linspace(-0.05, 0.08, 400)
    s = width(cut(xs, ys, Xz))[2]
    ax3.plot(
        (Xz - f0) / a**2,
        s / a**3,
        color=col[a],
        lw=1.6 if a == 1 else 1.0,
        ls="-" if a == 1 else (0, (4, 3)),
        label=f"$a$ = {a:g} µm",
    )
    ax3.plot((rows[-1][1] - f0) / a**2, rows[-1][2] / a**3, "o", color=col[a], ms=5)
ax3.axvline(0, color=ink, lw=0.9, ls="--")
ax3.set(
    xlabel="$(x - f_0)/a^2$ (µm$^{-1}$)",
    ylabel="RMS width / $a^3$ (µm$^{-2}$)",
    ylim=(0, None),
)
ax3.grid(True, color=grid, lw=0.8)
ax3.set_title(
    "(c) Near the minimum, rescaled by launch half-width $a$\nDots: minima at plane spacing 10$^{-6}$ µm"
)
ax3.legend(loc="upper center", fontsize=8, framealpha=0.95)

fig.suptitle(
    rf"Finite parallel beams in $v_0(y)$ = {vmin:g} + {k:g}$y^2$ µm/s, $W$ = {W:g} µm, $\Omega_0$ = 0, no noise",
    fontsize=11,
)
fig.savefig("figures/beam_focus.png")
print("saved figures/beam_focus.png")
