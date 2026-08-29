"""Mod two-node steering in prescribed parabolic propulsion-speed field
snapshot(): one instantaneous state, not a time step
reference(): separate analytic uniform-field example, unrelated to parabolic field
units µm, s, rad. zeta has no numerical value -> forces + torques per zeta
parameter values illustrative, not measured
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


# %% model
def field(y, vmin, k):
    """propulsion setting at height y, prescribed speed, not a potential/flow"""
    return vmin + k * y**2


def cross(a, b):
    """z component of planar cross product"""
    return a[0] * b[1] - a[1] * b[0]


def snapshot(x=0.0, y=1.5, deg=0.0, Cw=1, W=1.0, vmin=2.0, k=0.15):
    """one instantaneous state, defaults give worked base state"""
    theta = np.radians(deg)
    r = np.array([x, y])

    # forward + left unit vectors, left/right follow heading, not screen
    e = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-np.sin(theta), np.cos(theta)])
    rL = r + W / 2 * n
    rR = r - W / 2 * n

    # each sensor reads field at own node, whatever the wiring
    vL = field(rL[1], vmin, k)
    vR = field(rR[1], vmin, k)

    # wiring only picks which reading drives which actuator (forces per zeta)
    if Cw == 1:
        fL, fR = vL, vR
    else:
        fL, fR = vR, vL

    # overdamped balance w/ GammaT = 2 zeta, GammaR = zeta W^2 / 2
    vbar = (vL + vR) / 2
    rdot = vbar * e
    thetadot = Cw * (vR - vL) / W
    tau = Cw * W / 2 * (vR - vL)  # tau/zeta, µm^2/s

    # torque per actuator about center, lever arm is offset from center, not node pos
    tauL = cross(rL - r, fL * e)
    tauR = cross(rR - r, fR * e)

    return {
        "deg": deg,
        "theta": theta,
        "Cw": Cw,
        "W": W,
        "vmin": vmin,
        "k": k,
        "r": r,
        "e": e,
        "n": n,
        "rL": rL,
        "rR": rR,
        "vL": vL,
        "vR": vR,
        "fL": fL,
        "fR": fR,
        "vbar": vbar,
        "rdot": rdot,
        "thetadot": thetadot,
        "kappa": thetadot / vbar,
        "tau": tau,
        "tauL": tauL,
        "tauR": tauR,
    }


def reference(v, omega, t):
    """analytic path from origin, initial heading +x, constant v + omega"""
    if omega == 0:
        return v * t, 0 * t
    x = v * np.sin(omega * t) / omega
    # half-angle form <- 1 - cos(omega t) cancels to 0 at small omega
    y = 2 * v * np.sin(omega * t / 2) ** 2 / omega
    return x, y


def report(s, title):
    pair = lambda p: f"({p[0]:.6f}, {p[1]:.6f})"
    print(title)
    print(
        f"  W = {s['W']:g} µm, vmin = {s['vmin']:g} µm/s, "
        f"k = {s['k']:g} /(µm s), Cw = {s['Cw']:+d}"
    )
    print(
        f"  center      {pair(s['r'])} µm, heading {s['deg']:g} deg = {s['theta']:.10f} rad"
    )
    print(f"  left node   {pair(s['rL'])} µm, reads {s['vL']:.6f} µm/s")
    print(f"  right node  {pair(s['rR'])} µm, reads {s['vR']:.6f} µm/s")
    print(f"  center speed {s['vbar']:.6f} µm/s, velocity {pair(s['rdot'])} µm/s")
    print(f"  field-induced angular velocity {s['thetadot']:.6f} rad/s")
    print(f"  curvature {s['kappa']:.10f} /µm")
    print(
        f"  tau/zeta {s['tau']:.6f} µm²/s (left {s['tauL']:+.6f}, right {s['tauR']:+.6f})"
    )
    print()


def check(name, got, want, tol=1e-12):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert np.allclose(got, want, rtol=0, atol=tol), (
        f"{name}: got {got}, expected {want}"
    )


def match(s, tol=1e-12, **want):
    """named entries of one state vs hand values, tol = precision they were quoted to"""
    for key, value in want.items():
        check(key, s[key], value, tol)


def arrow(ax, tail, tip, color="k", lw=1.5, style="-|>"):
    props = {
        "arrowstyle": style,
        "color": color,
        "lw": lw,
        "shrinkA": 0,
        "shrinkB": 0,
        "mutation_scale": 14,
    }
    ax.annotate("", xy=tip, xytext=tail, arrowprops=props)


def arc(ax, center, radius, start, end):
    """arc between two angles (rad), arrowhead at end"""
    phi = np.linspace(start, end, 40)
    x = center[0] + radius * np.cos(phi)
    y = center[1] + radius * np.sin(phi)
    ax.plot(x, y, color="k", lw=1)
    arrow(ax, (x[-2], y[-2]), (x[-1], y[-1]), lw=1)


# %% worked states
base = snapshot()
tilted = snapshot(deg=20)
report(base, "worked state, heading 0 deg")
report(tilted, "comparison state, heading 20 deg")

# each variation changes one thing, rest stays at base state
crossed = snapshot(Cw=-1)
raised = snapshot(vmin=4.0)
flat = snapshot(k=0.0)
upright = snapshot(deg=90)
middle = snapshot(y=0.0)
backward = snapshot(deg=180)
narrow = snapshot(W=0.5)
shifted = snapshot(x=5.0)

print("single changes from the base state")
print("  speeds and forces per zeta in µm/s, thetadot in rad/s, kappa in 1/µm")
print(
    f"  {'':<18}{'vL':>9}{'vR':>9}{'fL':>9}{'fR':>9}{'vbar':>9}{'thetadot':>11}{'kappa':>15}"
)
cases = [
    ("base", base),
    ("crossed wiring", crossed),
    ("vmin = 4", raised),
    ("k = 0", flat),
    ("heading 90 deg", upright),
    ("centerline y = 0", middle),
    ("heading 180 deg", backward),
    ("W = 0.5", narrow),
    ("x = 5", shifted),
]
for name, s in cases:
    print(
        f"  {name:<18}{s['vL']:9.4f}{s['vR']:9.4f}{s['fL']:9.4f}{s['fR']:9.4f}"
        f"{s['vbar']:9.4f}{s['thetadot']:+11.4f}{s['kappa']:+15.10f}"
    )
center_value = field(base["r"][1], base["vmin"], base["k"])
print(
    f"  center sampling at the base state would give {center_value:.4f} µm/s, "
    f"node averaging gives {base['vbar']:.4f} µm/s"
)
print()

# %% steering scan + reference paths
# each height is separate right-facing state, via node sampling
heights = np.linspace(-3, 3, 61)
rate_s = np.array([snapshot(y=y)["thetadot"] for y in heights])
rate_c = np.array([snapshot(y=y, Cw=-1)["thetadot"] for y in heights])
slope_s = (rate_s[-1] - rate_s[0]) / (heights[-1] - heights[0])
slope_c = (rate_c[-1] - rate_c[0]) / (heights[-1] - heights[0])

# analytic curves sampled at observation times, not integrated
v, omega, tend = 2.0, 0.8, 8.0
t = np.linspace(0, tend, 500)
x0, y0 = reference(v, 0.0, t)
x1, y1 = reference(v, omega, t)

# %% checks
six = 1e-6  # six-decimal table values
ten = 1e-9  # ten-digit quoted values

# geometry at both worked headings
check("20 deg in radians", tilted["theta"], 0.3490658504, ten)
check("20 deg normal", tilted["n"], (-0.342020, 0.939693), six)
for s in (base, tilted):
    r, e, n, rL, rR = s["r"], s["e"], s["n"], s["rL"], s["rR"]
    check("heading length", e @ e, 1)
    check("normal length", n @ n, 1)
    check("heading dot normal", e @ n, 0)
    check("midpoint", (rL + rR) / 2, r)
    check("node separation", np.linalg.norm(rL - rR), s["W"])
    # left node counterclockwise of heading, right node clockwise
    check("left of heading", cross(e, rL - r), s["W"] / 2)
    check("right of heading", cross(e, rR - r), -s["W"] / 2)

# worked states
match(
    base,
    rL=(0, 2),
    rR=(0, 1),
    vL=2.6,
    vR=2.15,
    vbar=2.375,
    rdot=(2.375, 0),
    thetadot=-0.45,
    tau=-0.225,
)
match(
    tilted,
    six,
    rL=(-0.171010, 1.969846),
    rR=(0.171010, 1.030154),
    vL=2.582044,
    vR=2.159182,
    vbar=2.370613,
    rdot=(2.227648, 0.810798),
    thetadot=-0.422862,
    tau=-0.211431,
)

# torque node by node -> angular velocity, + force balance for translation
match(base, tauL=-1.3, tauR=1.075)
for s in (base, tilted, crossed, narrow):
    check("torque sum", s["tauL"] + s["tauR"], s["tau"])
    check("torque / GammaR", s["tau"] / (s["W"] ** 2 / 2), s["thetadot"])
    check("force balance", 2 * s["rdot"], (s["fL"] + s["fR"]) * s["e"])

# single changes from base state
match(crossed, vL=2.6, vR=2.15, fL=2.15, fR=2.6, vbar=2.375, thetadot=0.45, tau=0.225)
match(flat, vL=2, vR=2, vbar=2, thetadot=0)
match(raised, vL=4.6, vR=4.15, vbar=4.375, thetadot=-0.45)
match(base, ten, kappa=-0.1894736842)
match(raised, ten, kappa=-0.1028571429)
check("90 deg node heights", (upright["rL"][1], upright["rR"][1]), (1.5, 1.5))
match(upright, vL=2.3375, vR=2.3375, vbar=2.3375, thetadot=0)
check("centerline node heights", (middle["rL"][1], middle["rR"][1]), (0.5, -0.5))
match(middle, vL=2.0375, vR=2.0375, vbar=2.0375, thetadot=0)
check("180 deg node heights", (backward["rL"][1], backward["rR"][1]), (1, 2))
match(backward, vL=2.15, vR=2.6, thetadot=0.45)
# de/dt = thetadot * n, so negative y component tilts heading toward y = 0
assert backward["thetadot"] * backward["n"][1] < 0, (
    "180 deg heading turns away from the centerline"
)
# W cancels from turning rate, not from speed; x plays no part
match(narrow, vbar=2.346875, thetadot=-0.45)
match(shifted, rL=(5, 2), rR=(5, 1), vL=2.6, vR=2.15, vbar=2.375, thetadot=-0.45)

# exact quadratic identities, 2nd route to node calc
for W in (0.5, 1.0):
    for y in (-2.0, 0.0, 1.5):
        for deg in (0, 20, 90, 135, 180, 250):
            s = snapshot(y=y, deg=deg, W=W)
            c = np.cos(s["theta"])
            check("reading difference", s["vR"] - s["vL"], -2 * s["k"] * W * y * c)
            check(
                "mean reading",
                s["vbar"],
                s["vmin"] + s["k"] * y**2 + s["k"] * W**2 / 4 * c**2,
            )
            check("turning rate", s["thetadot"], -2 * s["k"] * y * c)

# steering lines through origin
check("straight wiring steering", rate_s, -0.30 * heights)
check("crossed wiring steering", rate_c, 0.30 * heights)

# reference paths
check("both paths start at the origin", (x0[0], y0[0], x1[0], y1[0]), 0)
check("straight path at 8 s", (x0[-1], y0[-1]), (16, 0))
check("circle radius", v / omega, 2.5)
check("distance from (0, 2.5)", np.hypot(x1, y1 - 2.5), 2.5)
check("quarter turn", reference(v, omega, np.pi / (2 * omega)), (2.5, 2.5))
# counterclockwise -> polar angle about circle center keeps growing
assert np.all(np.diff(np.unwrap(np.arctan2(y1 - 2.5, x1))) > 0), (
    "circle is not counterclockwise"
)

# small rotation vs series, as ratios so tiny y values really get tested
for w in (1e-4, 1e-6, 1e-9, 1e-12):
    a = w * tend
    xw, yw = reference(v, w, tend)
    check("small-rotation x", xw / (v * tend * (1 - a**2 / 6)), 1)
    check("small-rotation y", yw / (v * tend * a / 2 * (1 - a**2 / 12)), 1)

print("all checks passed")
print(
    "  absolute tolerances: 1e-12 exact values, 1e-9 ten-digit values, 1e-6 six-decimal table"
)
print()

# %% geometry figure
os.makedirs("figures", exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
blue, orange, rule, ink = "#2a78d6", "#eb6834", "#9a9890", "#52514e"

# snapshot to draw, base for 0 deg case
geom = tilted
r, e, rL, rR = geom["r"], geom["e"], geom["rL"], geom["rR"]
fig, ax = plt.subplots(figsize=(8.8, 6.4), layout="constrained")

# v0 depends only on y -> horizontal bands
xlim, ylim = (-1.8, 2.9), (-0.8, 3.1)
bands = np.linspace(ylim[0], ylim[1], 400)
wash = LinearSegmentedColormap.from_list("wash", ["#fef6f1", "#f8cab8"])
im = ax.imshow(
    field(bands, geom["vmin"], geom["k"]).reshape(-1, 1),
    extent=xlim + ylim,
    origin="lower",
    aspect="equal",
    cmap=wash,
    vmin=geom["vmin"],
)
fig.colorbar(im, ax=ax, shrink=0.85, label="Propulsion setting $v_0(y)$ (µm/s)")
ax.text(
    xlim[0] + 0.08,
    2.92,
    rf"$v_0(y) = v_{{\min}} + k y^2$, $k$ = {geom['k']:g} (µm s)$^{{-1}}$",
)
ax.axhline(0, color=rule, lw=1)
ax.text(
    xlim[0] + 0.08,
    0.06,
    rf"Centerline $y=0$, field minimum $v_{{\min}}$ = {geom['vmin']:g} µm/s",
)

# rigid connector, nodes + center
ax.plot([rL[0], rR[0]], [rL[1], rR[1]], "-o", color="k", lw=3, ms=11, zorder=3)
ax.plot(*r, "o", mfc="white", mec="k", mew=1.5, ms=8, zorder=4)
ax.text(
    rL[0] - 0.16,
    rL[1] + 0.12,
    f"Left node\nreads $v_L$ = {geom['vL']:.3f} µm/s",
    ha="right",
    va="center",
)
ax.text(
    rR[0], rR[1] - 0.14, f"Right node\nreads $v_R$ = {geom['vR']:.3f} µm/s", va="top"
)
ax.text(r[0] - 0.24, r[1], f"Center ({r[0]:g}, {r[1]:g}) µm", ha="right", va="center")

# node separation, just behind connector
back = -0.14 * e
arrow(ax, rL + back, rR + back, lw=1, style="<|-|>")
mark = (r + rR) / 2 + back
ax.text(mark[0] - 0.08, mark[1], f"$W$ = {geom['W']:g} µm", ha="right", va="center")

# actuator forces, one length scale along heading
scale = 0.6  # arrow length in µm per µm/s of F/zeta
tipL = rL + scale * geom["fL"] * e
tipR = rR + scale * geom["fR"] * e
arrow(ax, rL, tipL, blue, lw=2.5)
arrow(ax, rR, tipR, blue, lw=2.5)
ax.text(tipL[0] + 0.05, tipL[1] + 0.05, rf"$F_L/\zeta$ = {geom['fL']:.3f} µm/s")
ax.text(tipR[0] + 0.05, tipR[1] - 0.05, rf"$F_R/\zeta$ = {geom['fR']:.3f} µm/s")

# heading + its angle, counterclockwise from +x
tip = r + 0.95 * e
arrow(ax, r, tip)
ax.text(tip[0] + 0.05, tip[1] + 0.03, r"Heading $\hat{\mathbf{e}}$", va="center")
ax.plot([r[0], r[0] + 0.92], [r[1], r[1]], color="k", lw=0.8)
arc(ax, r, 0.75, 0, geom["theta"])
ax.text(r[0] + 0.82, r[1] + 0.17, rf"$\theta$ = {geom['deg']:g}°", va="center")

# coord axes + positive rotation sense
o = np.array([1.1, -0.62])
arrow(ax, o, o + (0.45, 0))
arrow(ax, o, o + (0, 0.45))
ax.text(o[0] + 0.5, o[1], "+$x$", va="center")
ax.text(o[0], o[1] + 0.5, "+$y$", ha="center")
ax.text(o[0] - 0.1, o[1], "⊙ +$z$ out of page", ha="right", va="center")
arc(ax, o, 0.28, 0.3, 1.35)
ax.text(o[0] + 0.32, o[1] + 0.27, r"+$\theta$ counterclockwise", va="center")

ax.set(xlim=xlim, ylim=ylim, xlabel="$x$ (µm)", ylabel="$y$ (µm)")
wiring = "straight wiring" if geom["Cw"] == 1 else "crossed wiring"
ax.set_title(
    "Two-node vehicle in the parabolic propulsion-speed field\n"
    f"Instantaneous snapshot, $\\theta$ = {geom['deg']:g}°, {wiring} ($C_w$ = {geom['Cw']:+d}). "
    "Force arrows share one length scale. Illustrative values."
)
fig.savefig("figures/geometry.png")

# %% steering figure
fig, ax = plt.subplots(figsize=(7.6, 5), layout="constrained")
ax.axhline(0, color=rule, lw=1)
ax.axvline(0, color=rule, lw=1)
ax.plot(
    heights,
    rate_s,
    color=blue,
    lw=2,
    label=f"Straight wiring, $C_w$ = +1, slope ${slope_s:+.2f}$ rad/(s µm)",
)
ax.plot(
    heights,
    rate_c,
    color=orange,
    lw=2,
    label=f"Crossed wiring, $C_w$ = −1, slope ${slope_c:+.2f}$ rad/(s µm)",
)

# worked states
ywork = base["r"][1]
ax.plot(ywork, base["thetadot"], "o", color=blue, ms=8, mec="white", mew=1.5, zorder=4)
ax.plot(
    ywork, crossed["thetadot"], "o", color=orange, ms=8, mec="white", mew=1.5, zorder=4
)
ax.annotate(
    f"Straight wiring at $y$ = {ywork:g} µm\n${base['thetadot']:+.3f}$ rad/s",
    xy=(ywork, base["thetadot"]),
    xytext=(0.12, -0.74),
    va="center",
    arrowprops={"arrowstyle": "-", "color": rule, "lw": 1, "shrinkB": 5},
)
ax.annotate(
    f"Crossed wiring at $y$ = {ywork:g} µm\n${crossed['thetadot']:+.3f}$ rad/s",
    xy=(ywork, crossed["thetadot"]),
    xytext=(0.12, 0.74),
    va="center",
    arrowprops={"arrowstyle": "-", "color": rule, "lw": 1, "shrinkB": 5},
)

ax.text(0.06, -0.95, "Centerline $y$ = 0", color=ink)
ax.text(-3.0, 0.03, "Counterclockwise (+)", color=ink)
ax.text(-3.0, -0.09, "Clockwise (−)", color=ink)
ax.set(
    xlim=(-3.1, 3.1),
    ylim=(-1.0, 1.0),
    xlabel="Center height $y$ (µm)",
    ylabel=r"Field-induced angular velocity $\dot{\theta}_{\rm field}$ (rad/s)",
)
ax.set_title(
    "Instantaneous turning rate at heading $\\theta$ = 0\n"
    "Separate vehicle states, not a time evolution. "
    f"Illustrative $k$ = {base['k']:g} (µm s)$^{{-1}}$."
)
fig.legend(loc="outside lower center", frameon=False)
fig.savefig("figures/steering.png")

# %% reference figure
fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
ax.plot(x0, y0, color=blue, lw=2, label=r"$\omega$ = 0: straight path")
ax.plot(
    x1,
    y1,
    color=orange,
    lw=2,
    label=rf"$\omega$ = +{omega:g} rad/s: counterclockwise circle, radius {v / omega:g} µm, "
    f"center (0, {v / omega:g}) µm",
)

# direction of travel
for i in (60, 215, 340):
    arrow(ax, (x1[i], y1[i]), (x1[i + 5], y1[i + 5]), orange, lw=2)
arrow(ax, (x0[250], y0[250]), (x0[255], y0[255]), blue, lw=2)

ax.plot(0, 0, "o", color="k", ms=8, mec="white", mew=1.5, zorder=5)
ax.plot(x0[-1], y0[-1], "o", color=blue, ms=8, mec="white", mew=1.5, zorder=4)
ax.plot(x1[-1], y1[-1], "o", color=orange, ms=8, mec="white", mew=1.5, zorder=4)
ax.annotate(
    "Start, $t$ = 0 s, heading +$x$",
    xy=(0, 0),
    xytext=(-2.9, -0.95),
    arrowprops={"arrowstyle": "-", "color": rule, "lw": 1, "shrinkB": 5},
)
ax.annotate(
    f"$t$ = {tend:g} s, ({x0[-1]:g}, {y0[-1]:g}) µm",
    xy=(x0[-1], y0[-1]),
    xytext=(12.2, 0.7),
    arrowprops={"arrowstyle": "-", "color": rule, "lw": 1, "shrinkB": 5},
)
ax.annotate(
    f"$t$ = {tend:g} s, {omega * tend / (2 * np.pi):.2f} turns, "
    f"({x1[-1]:.2f}, {y1[-1]:.2f}) µm",
    xy=(x1[-1], y1[-1]),
    xytext=(1.6, -0.95),
    arrowprops={"arrowstyle": "-", "color": rule, "lw": 1, "shrinkB": 5},
)

ax.set_aspect("equal")
ax.set(
    xlim=(-3.2, 17),
    ylim=(-1.4, 5.6),
    xlabel="$x$ (µm)",
    ylabel="$y$ (µm)",
    xticks=range(-2, 17, 2),
    yticks=range(0, 6, 2),
)
ax.set_title(
    "Uniform-field reference paths, separate from the parabolic field\n"
    f"Analytic curves at $v$ = {v:g} µm/s, observed from $t$ = 0 to {tend:g} s. "
    r"$\omega$ is an independent intrinsic rotation. Illustrative values."
)
ax.legend(loc="upper right", frameon=False)
fig.savefig("figures/free_motion.png")
print("wrote figures/geometry.png, figures/steering.png, figures/free_motion.png")
