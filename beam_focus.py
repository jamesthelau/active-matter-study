"""week 12, where is a finite parallel beam narrowest in the parabolic field, and how wide is it there?
Week 2's lens again: v0(y) = vmin + k y², W = 1 µm, straight wiring, Omega0 = 0, exact two-node
readings, no noise. Week 2 followed single rays to their first axis crossing; here a whole beam
leaves x = 0 heading +x and is cut by common planes x = X. Each ray's first forward crossing of a
plane is interpolated on its straight Euler step, and the beam width is the RMS of y about the beam
centroid there.

Beams uniform in launch height over |y0| <= a, a = 1 and 0.1 µm. N rays at the midpoints of N equal
bins, weight 1/N each, stand in for the uniform distribution (midpoint rule).

Week 13 (added 2026-12-10): the a = 1 µm beam with launch headings spread too. Heading uniform over
±sqrt(3) s, so s is its RMS, independent of height; s = 0, 0.01, 0.05, 0.2 deg. Every one of the N
heights is paired with each of M midpoint headings, weight 1/(N M).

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
spreads = (0.0, 0.01, 0.05, 0.2)  # deg, Week 13 RMS heading spreads
M = 20  # headings per launch height, Week 13
vstar = vmin + k * W**2 / 4
f0 = np.pi / 2 * np.sqrt(vstar / (2 * k))  # near-axis first crossing, Week 2


def launch(a, n, spread=0.0, m=1):
    """n midpoint heights in [-a, a] x m midpoint headings in ±sqrt(3) spread (rad), every pairing"""
    y = a * (2 * (np.arange(n) + 0.5) / n - 1)
    th = np.sqrt(3) * spread * (2 * (np.arange(m) + 0.5) / m - 1)
    return np.repeat(y, m), np.tile(th, n)


def beam(a, n=N, h=h, k=k, spread=0.0, m=1):
    """Euler for the rays of launch() -> paths x, y [step, ray]; spread 0, m 1 = parallel beam"""
    y, th = launch(a, n, spread, m)
    x = np.zeros(y.size)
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

# %% Week 13: how much spread in launch heading can the focus take? a = 1 µm only
kap = np.pi / (2 * f0)
x0, w0 = res[1.0][3][-1][1:]  # Week 12, parallel
print(
    f"Week 13: headings uniform over ±sqrt(3) s (RMS s), independent of height; a = 1 µm, {N} heights x {M} headings "
    f"at bin midpoints -> sampled RMS s sqrt(1 - 1/M²) = {np.sqrt(1 - 1 / M**2):.5f} s"
)
print(
    f"  near-focus estimate: width ≈ sqrt(w0² + (s/kappa)²), kappa = pi/(2 f0) = {kap:.6f} 1/µm (1/kappa = "
    f"{1 / kap:.4f} µm/rad), w0 = {w0:.4e} µm (Week 12); the two terms match at s = {np.degrees(kap * w0):.4f} deg"
)

# zero spread through the M-heading path (each height repeated M times) -> Week 12's numbers again
rows = narrowest(*beam(1.0, m=M), dx_end=1e-8)
print(
    f"  zero spread, {N} x {M} rays: x_min {rows[4][1]:.6f} µm, width {rows[4][2]:.6e} µm at 1e-6 µm planes "
    f"(Week 12: {x0:.6f}, {w0:.6e})"
)
assert rows[4][1] == x0 and abs(rows[4][2] / w0 - 1) < 1e-12

# planes refined to 1e-8 µm here: the minimum barely moves
spread_res = {}
for deg in spreads:
    xs, ys = beam(1.0, spread=np.radians(deg), m=M)
    n = width(cut(xs, ys, X))[0]
    assert n.min() == N * M, "a ray missed a plane"
    spread_res[deg] = (xs, ys, narrowest(xs, ys, dx_end=1e-8))
print(f"  every ray reaches every plane, all spreads: {N * M} of {N * M}")
xr, wr = spread_res[0.0][2][-1][1:]
print(
    f"  {'s (deg)':>8}{'x_min (µm)':>13}{'change (µm)':>13}{'min width (µm)':>16}{'/ parallel':>12}{'estimate':>10}"
    f"{'angle gain (µm/rad)':>21}"
)
for deg in spreads:
    xm, wm = spread_res[deg][2][-1][1:]
    s = np.radians(deg)
    gain = (
        f"{np.sqrt(wm**2 - wr**2) / (s * np.sqrt(1 - 1 / M**2)):21.4f}" if deg else ""
    )
    print(
        f"  {deg:8g}{xm:13.8f}{xm - xr:+13.2e}{wm:16.6e}{wm / wr:12.5f}{np.sqrt(1 + (s / (kap * wr)) ** 2):10.5f}"
        + gain
    )
print(
    "  angle gain = sqrt(width² - parallel width²) / sampled RMS heading; near-axis value 1/kappa"
)
print("  same quantities at coarser planes (the zoom's own levels):")
print(
    f"  {'spacing (µm)':>13}"
    + "".join(
        f"{format(d, 'g') + ' deg: change':>21}{'/ parallel':>11}" for d in spreads[1:]
    )
)
for i in (4, 5, 6):
    print(
        f"  {spread_res[0.0][2][i][0]:13g}"
        + "".join(
            f"{spread_res[d][2][i][1] - spread_res[0.0][2][i][1]:+21.2e}{spread_res[d][2][i][2] / spread_res[0.0][2][i][2]:11.5f}"
            for d in spreads[1:]
        )
    )

# uniform field: straight rays, y = y0 + x tan(theta0) exactly
s = np.radians(spreads[-1])
y0, th0 = launch(1.0, N, s, M)
exact = y0 + X[:, None] * np.tan(th0)
xs, ys = beam(1.0, k=0.0, spread=s, m=M)
Y = cut(xs, ys, X)
we = width(exact)[2]
wf = width((y0 + f0 * np.tan(th0))[None])[2][0]
print(
    f"  uniform field (k = 0), s = {spreads[-1]:g} deg: rays reaching {width(Y)[0].min()}/{N * M}; largest "
    f"|y - (y0 + x tan theta0)| = {np.abs(Y - exact).max():.1e} µm"
)
print(
    f"    exact width {we[0]:.6f} µm at x = 0, {wf:.6f} at x = f0 ({wf / we[0] - 1:+.2e}), {we[-1]:.6f} at x = {X[-1]:g} µm"
)
assert width(Y)[0].min() == N * M and np.abs(Y - exact).max() < 1e-12
print()

# refinement: each row against its own zero spread
print(
    "Week 13 refinement; change in x_min and width / parallel, each against the same row's zero spread; planes to 1e-8 µm"
)
for name, runs in (
    ("h (s)", [(hh, hh, N, M) for hh in (0.01, 0.005, 0.0025, 0.00125, 0.000625)]),
    ("M", [(mm, h, N, mm) for mm in (10, 20, 40)]),
    ("N", [(nn, h, nn, M) for nn in (100, 200, 400)]),
):
    print(
        f"  {name:>8}"
        + "".join(
            f"{format(d, 'g') + ' deg: change':>21}{'/ parallel':>11}"
            for d in spreads[1:]
        )
    )
    for key, hh, nn, mm in runs:
        r = [
            narrowest(*beam(1.0, nn, hh, spread=np.radians(d), m=mm), dx_end=1e-8)[-1][
                1:
            ]
            for d in spreads
        ]
        print(
            f"  {key:8g}"
            + "".join(f"{xm - r[0][0]:+21.2e}{wm / r[0][1]:11.5f}" for xm, wm in r[1:])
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
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(
    2, 2, figsize=(13, 10), layout="constrained"
)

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

# (d) Week 13: a = 1 µm with heading spread
Xz = f0 + np.linspace(-0.03, 0.07, 400)
for deg, c in zip(spreads, (ink, "#a9cbf2", "#5d9be3", "#1d4f91")):
    xs, ys, rows = spread_res[deg]
    ax4.plot(
        Xz - f0,
        width(cut(xs, ys, Xz))[2] * 1e3,
        color=c,
        lw=1.4,
        label=f"$s$ = {deg:g}°",
    )
    ax4.plot(rows[-1][1] - f0, rows[-1][2] * 1e3, "o", color=c, ms=5)
    est = np.hypot(wr, np.radians(deg) / kap) * 1e3
    ax4.plot(
        rows[-1][1] - f0 + np.array([-0.012, 0.012]),
        [est, est],
        color=c,
        lw=1.2,
        ls=(0, (2, 1.5)),
    )
ax4.axvline(0, color=ink, lw=0.9, ls="--")
ax4.set(xlabel="$x - f_0$ (µm)", ylabel="RMS width (nm)", ylim=(0, None))
ax4.grid(True, color=grid, lw=0.8)
ax4.set_title(
    "(d) $a$ = 1 µm, launch headings uniform with RMS spread $s$\n"
    "Dots: minima (10$^{-8}$ µm planes); dashes: $\\sqrt{w_0^2 + (s/\\kappa)^2}$"
)
ax4.legend(loc="lower left", fontsize=8, framealpha=0.95)

fig.suptitle(
    rf"Finite beams in $v_0(y)$ = {vmin:g} + {k:g}$y^2$ µm/s, $W$ = {W:g} µm, $\Omega_0$ = 0, no noise",
    fontsize=11,
)
fig.savefig("figures/beam_focus.png")
print("saved figures/beam_focus.png")
