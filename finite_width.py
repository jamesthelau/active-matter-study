"""Week 3- finite-width node sampling vs the local gradient approximation
Same two-node model as week1.py, straight wiring (Cw = +1), one fixed state:
field, center and heading held, only W varies. No time stepping, so every gap
below is a model difference, not integration error.

µm, s, rad throughout; values illustrative, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% setup
# Week 1's 20 deg state: theta != 0, so the projection onto n matters
r = np.array([0.0, 1.5])
deg = 20.0
theta = np.radians(deg)
n = np.array([-np.sin(theta), np.cos(theta)])  # left normal
c = n[1]  # v0 = v0(y)  =>  d/dn = n_y d/dy = cos(theta) d/dy
widths = 2.0 ** np.arange(2, -7, -1)  # 4 µm down to 1/64 µm, halving

vmin, k = 2.0, 0.15  # Week 1 quadratic
q = 1.0  # 1/µm
a = 2 * k / q**2  # µm/s, same curvature at y = 0 as quadratic


# each returns (v0, v0', v0'', v0''') in y, analytic
def quad(y):
    return vmin + k * y**2, 2 * k * y, 2 * k, 0.0


def cosine(y):
    return (
        vmin + a * (1 - np.cos(q * y)),
        a * q * np.sin(q * y),
        a * q**2 * np.cos(q * y),
        -a * q**3 * np.sin(q * y),
    )


# %% nodes vs center + gradient
# Taylor along n, both gaps start at W^2:
#   speed    vbar - v0             =  W^2/8  d2v/dn2 + O(W^4)
#   turning  thetadot - grad law   = -W^2/24 d3v/dn3 + O(W^4)
# even derivs -> speed, odd derivs past the 1st -> turning
res = {}
for name, field in (("quadratic", quad), ("cosine", cosine)):
    v0, dv, d2v, d3v = field(r[1])
    # center model: v0 and grad v0 at r only (grad_x = 0 for these fields)
    grad = np.array([0.0, dv])
    thetadot_g = -n @ grad
    # node model, exact: v0 at y ± (W/2) n_y (fields of y only), every W at once
    vL = field(r[1] + widths / 2 * n[1])[0]
    vR = field(r[1] - widths / 2 * n[1])[0]
    vbar, thetadot = (vL + vR) / 2, (vR - vL) / widths
    res[name] = {
        "v0": v0,
        "thetadot_g": thetadot_g,
        "vbar": vbar,
        "thetadot": thetadot,
        "dspeed": vbar - v0,
        "dturn": thetadot - thetadot_g,
        "pspeed": widths**2 / 8 * c**2 * d2v,
        "pturn": -(widths**2) / 24 * c**3 * d3v,
    }
Q, C = res["quadratic"], res["cosine"]

print(
    f"fixed state: center ({r[0]:g}, {r[1]:g}) µm, heading {deg:g} deg, straight wiring, only W varies"
)
print(
    f"  left normal n = ({n[0]:.6f}, {n[1]:.6f}) -> d/dn = {c:.6f} d/dy for fields of y only"
)
print()

print(f"quadratic control: v0 = {vmin:g} + {k:g} y² µm/s")
print(
    f"  center model: speed {Q['v0']:.6f} µm/s, turning rate {Q['thetadot_g']:.6f} rad/s"
)
print("  gaps are node model minus center model; predicted = leading Taylor term")
print(
    f"  {'W (µm)':>9}{'node speed':>12}{'speed gap':>12}{'predicted':>12}"
    f"{'node turning':>14}{'turning gap':>13}"
)
for i, W in enumerate(widths):
    print(
        f"  {W:9.5f}{Q['vbar'][i]:12.6f}{Q['dspeed'][i]:12.4e}{Q['pspeed'][i]:12.4e}"
        f"{Q['thetadot'][i]:14.6f}{Q['dturn'][i]:13.1e}"
    )
print()

print(f"cosine field: v0 = {vmin:g} + {a:g} (1 - cos(q y)) µm/s, q = {q:g} /µm")
print(
    f"  center model: speed {C['v0']:.6f} µm/s, turning rate {C['thetadot_g']:.6f} rad/s"
)
print(
    f"  {'W (µm)':>9}{'speed gap':>12}{'predicted':>12}{'ratio':>8}"
    f"{'node turning':>14}{'turning gap':>13}{'predicted':>12}{'ratio':>8}{'overshoot':>11}"
)
for i, W in enumerate(widths):
    print(
        f"  {W:9.5f}{C['dspeed'][i]:12.4e}{C['pspeed'][i]:12.4e}{C['dspeed'][i] / C['pspeed'][i]:8.4f}"
        f"{C['thetadot'][i]:14.6f}{C['dturn'][i]:13.4e}{C['pturn'][i]:12.4e}"
        f"{C['dturn'][i] / C['pturn'][i]:8.4f}{C['thetadot_g'] / C['thetadot'][i] - 1:11.3%}"
    )
print("  ratio = gap / predicted, -> 1 as W -> 0")
print("  overshoot = how much harder grad law turns than nodes")
print()

# what the center model loses at the Week 1 width
i1 = list(widths).index(1.0)
print("at W = 1 µm, center model vs nodes")
for name, s in res.items():
    print(
        f"  {name:<9}  speed {s['dspeed'][i1]:.4f} µm/s low ({s['dspeed'][i1] / s['vbar'][i1]:.2%}), "
        f"turning off by {abs(s['dturn'][i1]):.4f} rad/s ({abs(s['dturn'][i1] / s['thetadot'][i1]):.2%})"
    )
print()

# %% checks
# Week 1 20 deg values at W = 1 µm (six-decimal output)
assert np.allclose(
    (Q["vbar"][i1], Q["thetadot"][i1]), (2.370613, -0.422862), rtol=0, atol=1e-6
)

# quadratic: grad law exact at every W, center speed misses exactly k W^2 cos^2 / 4
assert np.allclose(Q["dturn"], 0, rtol=0, atol=1e-12), "quadratic turning gap not zero"
assert np.allclose(Q["dspeed"], k * widths**2 * c**2 / 4, rtol=0, atol=1e-12)

# cosine closed form (product-to-sum), 2nd route to node readings at every W
z = q * c * widths / 2
assert np.allclose(C["thetadot"], C["thetadot_g"] * np.sin(z) / z, rtol=0, atol=1e-12)
assert np.allclose(
    C["dspeed"], a * np.cos(q * r[1]) * (1 - np.cos(z)), rtol=0, atol=1e-12
)

# W^2 scaling: ratio -> 1, gap / 4 per halving at small W
for gap, pred in ((C["dturn"], C["pturn"]), (C["dspeed"], C["pspeed"])):
    assert abs(gap[-1] / pred[-1] - 1) < 1e-4, "gap does not approach leading term"
    assert abs(gap[-2] / gap[-1] - 4) < 1e-3, "gap not shrinking like W^2"

# sin z / z < 1  =>  grad law overestimates turning here at every W
assert np.all(np.abs(C["thetadot"]) < abs(C["thetadot_g"]))

print("all checks passed")
print(
    f"  largest quadratic turning gap {np.abs(Q['dturn']).max():.1e} rad/s (rounding)"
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
blue, orange, ink = "#2a78d6", "#eb6834", "#52514e"
grid = {"which": "major", "color": "#e6e5e0", "lw": 0.8}

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")

ys = np.linspace(-3, 4.5, 400)
yn = r[1] + np.array([0.5, -0.5]) * c
ax1.plot(ys, quad(ys)[0], color=blue, lw=2, label="Quadratic field")
ax1.plot(ys, cosine(ys)[0], color=orange, lw=2, label="Cosine field")
ax1.plot(yn, quad(yn)[0], "o", color=blue, ms=7, mec="white", mew=1.2, zorder=3)
ax1.plot(yn, cosine(yn)[0], "o", color=orange, ms=7, mec="white", mew=1.2, zorder=3)
ax1.axvline(r[1], color=ink, lw=1, ls="--")
ax1.text(r[1] + 0.1, 1.86, "Center height 1.5 µm", color=ink, va="bottom")
ax1.set(xlabel="$y$ (µm)", ylabel="Propulsion setting $v_0(y)$ (µm/s)", ylim=(1.8, 4.8))
ax1.set_title(
    r"(a) Fields $v_{\min} + k y^2$ and $v_{\min} + a\,[1 - \cos(q y)]$"
    "\n"
    rf"Equal curvature at $y$ = 0. Dots: nodes at $W$ = 1 µm, $\theta$ = {deg:g}°"
)
ax1.legend(frameon=False, loc="upper left")

# (b) cosine only, quadratic gap is zero
ax2.loglog(
    widths,
    C["pturn"],
    "--",
    color=orange,
    lw=1.2,
    label=r"Prediction $-\frac{W^2}{24}\,\partial_n^3 v_0$",
)
ax2.loglog(
    widths,
    C["dturn"],
    "o",
    color=orange,
    ms=7,
    mec="white",
    mew=1.2,
    label="Cosine field",
)
ax2.text(
    0.97,
    0.04,
    "Quadratic field: zero at every width\n(rounding only, below $10^{-13}$ rad/s)",
    transform=ax2.transAxes,
    color=ink,
    ha="right",
)
ax2.set(
    xlabel="Node separation $W$ (µm)",
    ylabel=r"$\dot\theta_{\rm node} - \dot\theta_{\rm gradient}$ (rad/s)",
)
ax2.set_title(
    "(b) Turning rate: node difference minus gradient law\n"
    "Same center, heading and field at every width"
)
ax2.grid(True, **grid)
ax2.legend(frameon=False, loc="upper left")

ax3.loglog(widths, Q["pspeed"], "--", color=blue, lw=1.2)
ax3.loglog(
    widths,
    Q["dspeed"],
    "o",
    color=blue,
    ms=7,
    mec="white",
    mew=1.2,
    label="Quadratic field",
)
ax3.loglog(widths, C["pspeed"], "--", color=orange, lw=1.2)
ax3.loglog(
    widths,
    C["dspeed"],
    "o",
    color=orange,
    ms=7,
    mec="white",
    mew=1.2,
    label="Cosine field",
)
ax3.plot(
    [],
    [],
    "--",
    color=ink,
    lw=1.2,
    label=r"Prediction $\frac{W^2}{8}\,\partial_n^2 v_0$",
)
ax3.set(xlabel="Node separation $W$ (µm)", ylabel=r"$\bar v - v_0(\mathbf{r})$ (µm/s)")
ax3.set_title(
    "(c) Speed: node average minus center value\n"
    "Quadratic: exact at every width. Cosine: leading order"
)
ax3.grid(True, **grid)
ax3.legend(frameon=False, loc="upper left")

fig.savefig("figures/finite_width.png")
print("saved figures/finite_width.png")
