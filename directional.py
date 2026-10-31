"""week 10, does an asymmetric speed hill pass a parallel beam differently from its two sides?
A beam of 32 parallel launches crosses the hill from the left, heading +x, and separately from the
right, heading -x. Each pair of launches shares y = b and starts on the r0 = 9 µm circle. The
field is Week 8 hill with one dimensionless tilt from the brief,

v0(x, y) = v + A max(1 - r²/L², 0)³ (1 + eps x/L),   v = A = 2 µm/s, L = 6 µm,

so the hill is faster on its +x side for eps > 0 and still reads v at every launch and exit.
Straight wiring, Omega0 = 0 and no noise leave the tilt as the only thing that can tell the two
directions apart. Each node reads the field where it actually is, which depends on that
vehicle's own heading.

Measures, both defined before the first run:
  1. transmission: first outward crossing of r = R on the far half (x > 0 from the left, x < 0
     from the right), out of all 32 launches; timeouts and exits on x = 0 are counted and named
  2. residence: time the center spends in r < L before its first exit or T

Controls are the uniform field and eps = 0, where reflection in x makes the sides equal, plus
eps -> -eps, which should swap them. The step is refined twice on the asymmetric grid, and a
160-offset grid at 0.1 µm spacing tests whether a difference rests on one or two launches.
Reversal check: an outgoing path restarted at its exit with the heading turned by pi should
retrace itself to its launch point, exactly in continuous time and to O(h) with Euler. An
amplitude scan, kept apart from the main result, shows which differences appear at first order in A.

Units µm, s, rad. The tilted profile and eps = ±0.75 are illustrative, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# %% parameters -- Week 9's geometry and step, Week 8's hill, the brief's tilt
v = 2.0  # µm/s, background
A = 2.0  # µm/s
L = 6.0  # µm, hill radius
eps = 0.75  # |eps| < 1 keeps 1 + eps x/L > 0 inside r < L, so v0 >= v everywhere
W = 1.0  # µm
Cw = 1  # straight wiring
r0 = 9.0  # µm, launch circle; nodes start at r >= 8.5, outside the hill
R = 10.0  # µm, exit circle
h = 0.01  # s
T = 30.0  # s
bs = np.arange(-7.75, 8, 0.5)  # µm, the 32 offsets of Weeks 7-9
fine = (
    np.arange(-159, 160, 2) / 20
)  # µm, 0.1 spacing, symmetric, skips b = 0, contains bs
cases = {
    "uniform": (0.0, 0.0),
    "eps = 0": (A, 0.0),
    "eps = +0.75": (A, eps),
    "eps = -0.75": (A, -eps),
}
asym = "eps = +0.75"
sides = {-1: "left", 1: "right"}


def tilted(A, eps):
    """speed field as a function of node position; A = 0 gives the uniform control"""

    def field(x, y):
        return v + A * np.maximum(1 - (x**2 + y**2) / L**2, 0) ** 3 * (1 + eps * x / L)

    return field


def launch(b, side):
    """side -1: from the left, heading +x; side +1: from the right, heading -x"""
    b = np.asarray(b, float)
    return side * np.sqrt(r0**2 - b**2), b, np.full(b.shape, 0.0 if side < 0 else np.pi)


def beam(x, y, th, field, h=h, T=T, r_out=R, keep=False):
    """Forward Euler for many launches at once, with events solved on each straight step.

    The drift is written as in Weeks 8-9 with Omega0 = 0. Returns t, x, y, theta at the first
    outward crossing of r = r_out (nan if none by T), res = time with r < L up to that crossing
    or T, and with keep the stored path [step, x or y, launch]."""
    x, y, th = (np.array(q, float) for q in (x, y, th))
    steps = round(T / h)
    assert abs(steps * h - T) < 1e-9, f"{T} s is not a whole number of {h} s steps"
    out = {key: np.full(x.size, np.nan) for key in ("t", "x", "y", "theta")}
    res = np.zeros(x.size)
    alive = np.ones(x.size, bool)
    track = [np.stack([x, y])] if keep else None
    for i in range(steps):
        c, s = np.cos(th), np.sin(th)
        vL = field(
            x - W / 2 * s, y + W / 2 * c
        )  # left node r + (W/2) n, n = (-sin, cos)
        vR = field(x + W / 2 * s, y - W / 2 * c)
        xn = x + h * (vL + vR) / 2 * c
        yn = y + h * (vL + vR) / 2 * s
        thn = th + h * Cw * (vR - vL) / W

        # solve |p + f d| = r on this segment -- the larger root of r_out is the outward crossing
        dx, dy = xn - x, yn - y
        a2 = dx**2 + dy**2
        B = x * dx + y * dy
        disc = B**2 - a2 * (x**2 + y**2 - r_out**2)
        f = (-B + np.sqrt(np.maximum(disc, 0))) / a2
        hit = alive & (disc > 0) & (f > 0) & (f <= 1)
        # add the part of the segment inside r < L, cut at an exit -- time is linear along a step
        dL = B**2 - a2 * (x**2 + y**2 - L**2)
        q = np.sqrt(np.maximum(dL, 0))
        lo = np.clip((-B - q) / a2, 0, 1)
        hi = np.clip((-B + q) / a2, 0, np.where(hit, f, 1))
        res += np.where(alive & (dL > 0), h * np.maximum(hi - lo, 0), 0)
        if hit.any():
            for key, q0, q1 in (
                ("t", h * i, h * (i + 1)),
                ("x", x, xn),
                ("y", y, yn),
                ("theta", th, thn),
            ):
                out[key][hit] = (q0 + f * (q1 - q0))[hit]
        alive &= ~hit
        x, y, th = xn, yn, thn
        if keep:
            track.append(np.stack([x, y]))
        if not alive.any():
            break
    out["res"] = res
    if keep:
        out["path"] = np.array(track)
    return out


def wrap(q):
    return (q + np.pi) % (2 * np.pi) - np.pi


def measures(r, side):
    """far = exit x counted away from the launch side (> 0: far half); deflection in the left
    launch's frame, so a right launch is reflected in x first (heading theta -> pi - theta)"""
    defl = wrap(r["theta"]) if side < 0 else wrap(np.pi - r["theta"])
    return -side * r["x"], defl, r["res"]


def gap(p, q):
    """largest |p - q| where both exit"""
    assert (np.isnan(p) == np.isnan(q)).all(), "one run exits and its partner does not"
    return np.abs(p - q)[~np.isnan(p)].max(initial=0.0)


def blist(b):
    return ", ".join(f"{x:g}" for x in b) if len(b) else "none"


print("directional transmission through a tilted speed hill, noise off")
print(
    f"  v0(x, y) = {v:g} + A max(1 - r²/L², 0)³ (1 + eps x/L) µm/s, A = {A:g} µm/s, L = {L:g} µm; "
    f"eps = 0, ±{eps:g}; uniform control A = 0"
)
print(
    f"  W = {W:g} µm, Cw = {Cw:+d}, Omega0 = 0; launch circle r0 = {r0:g} µm, exit circle R = {R:g} µm; "
    f"h = {h:g} s, limit {T:g} s"
)
print(
    f"  {bs.size} offsets b = {bs[0]:g}..{bs[-1]:g} µm; left launch (-sqrt(r0² - b²), b) heading +x, "
    "right launch (+sqrt(r0² - b²), b) heading -x"
)
print(
    "  transmitted = first exit on the far half (x > 0 from the left, x < 0 from the right); "
    "residence = time with r < L before first exit or the limit"
)
print()

# %% the field itself -- positive, background at every launch node, peak pushed toward +x
xg, yg = np.meshgrid(np.linspace(-11, 11, 1101), np.linspace(-11, 11, 1101))
xl = np.linspace(-L, L, 120_001)
for key, (Ak, e) in cases.items():
    if not Ak:
        continue
    vg = tilted(Ak, e)(xg, yg)
    vx = tilted(Ak, e)(xl, 0 * xl)
    nodes = []
    for side in sides:
        x0, y0, th0 = launch(bs, side)
        nodes += [
            tilted(Ak, e)(x0 + sg * W / 2 * np.sin(th0), y0 - sg * W / 2 * np.cos(th0))
            for sg in (-1, 1)
        ]
    assert vg.min() >= v and all((q == v).all() for q in nodes)
    print(
        f"field, {key}: min {vg.min():g} µm/s on the grid; peak {vx.max():.4f} µm/s at x = {xl[vx.argmax()]:+.3f} µm "
        f"on y = 0; v0 at (∓3, 0) = {tilted(Ak, e)(-3.0, 0.0):.4f}, {tilted(Ak, e)(3.0, 0.0):.4f} µm/s"
    )
print("  every launch node reads v exactly (r >= 8.5 µm > L)")
print()

# %% every field, both sides
run = {}
for key, (Ak, e) in cases.items():
    for side in sides:
        run[key, side] = beam(*launch(bs, side), tilted(Ak, e), keep=key == asym)
m = {k: measures(r, k[1]) for k, r in run.items()}

print(
    f"transmission and residence, every launch in the denominator ({bs.size} per row)"
)
print(
    f"  {'field':<13}{'from':<7}{'transmitted':>12}{'no exit':>9}{'on x = 0':>10}{'smallest far x':>16}"
    f"{'mean res':>10}{'max res':>9}{'mean |defl|':>13}{'max |defl|':>12}"
)
print(
    f"  {'':<20}{'':>12}{'':>9}{'':>10}{'(µm)':>16}{'(s)':>10}{'(s)':>9}{'(deg)':>13}{'(deg)':>12}"
)
for key in cases:
    for side in sides:
        far, defl, res = m[key, side]
        noexit = np.isnan(far)
        print(
            f"  {key:<13}{sides[side]:<7}{(far > 0).sum():9d}/{bs.size}{noexit.sum():9d}{(far == 0).sum():10d}"
            f"{np.nanmin(far):16.3f}{res.mean():10.4f}{res.max():9.4f}{np.degrees(np.nanmean(np.abs(defl))):13.2f}"
            f"{np.degrees(np.nanmax(np.abs(defl))):12.2f}"
        )
        if noexit.any():
            print(f"    no exit by {T:g} s: b = {blist(bs[noexit])}")
print(
    "  far x = exit x measured away from the launch side; defl = exit heading change, right launches "
    "reflected in x first, > 0 is counterclockwise in the left launch's frame"
)
print()

print(
    "right minus left at each offset (right reflected in x); dres = res(right) - res(left); "
    "at b is blank (-) when the largest difference rounds to zero"
)
print(
    f"  {'field':<13}{'mean dres':>11}{'max |dres|':>12}{'at b':>7}{'mean |d defl|':>15}{'max |d defl|':>14}"
    f"{'at b':>7}{'transmission':>14}"
)
print(
    f"  {'':<13}{'(s)':>11}{'(s)':>12}{'(µm)':>7}{'(deg)':>15}{'(deg)':>14}{'(µm)':>7}{'R - L':>14}"
)
for key in cases:
    (farL, dL, rL), (farR, dR, rR) = m[key, -1], m[key, 1]
    dres, ddefl = rR - rL, np.degrees(dR - dL)
    p, q = np.argmax(np.abs(dres)), np.argmax(np.abs(ddefl))
    at_p, at_q = (
        f"{bs[k]:g}" if abs(d[k]) >= tol else "-"
        for k, d, tol in ((p, dres, 5e-6), (q, ddefl, 5e-4))
    )
    print(
        f"  {key:<13}{dres.mean():+11.5f}{abs(dres[p]):12.5f}{at_p:>7}{np.abs(ddefl).mean():15.3f}"
        f"{abs(ddefl[q]):14.3f}{at_q:>7}{(farR > 0).sum() - (farL > 0).sum():+14d}"
    )
print()

(farL, dL, rL), (farR, dR, rR) = m[asym, -1], m[asym, 1]
dres = rR - rL
share = np.sort(np.abs(dres))[::-1].cumsum() / np.abs(dres).sum()
print(
    f"paired launches, {asym}: far x + res in µm and s, defl in deg, -0.000 is rounding; eps = 0 res is "
    "the same from both sides"
)
print(
    f"  {'':7}{'from the left':^28}{'from the right, reflected':^28}{'':>12}{'right - left':^20}"
)
print(
    f"  {'b (µm)':>7}"
    + f"{'far x':>9}{'defl':>9}{'res':>10}" * 2
    + f"{'res, eps 0':>12}{'dres':>10}{'d defl':>10}"
)
for p, b in enumerate(bs):
    print(
        f"  {b:7g}{farL[p]:9.3f}{np.degrees(dL[p]):9.3f}{rL[p]:10.4f}{farR[p]:9.3f}{np.degrees(dR[p]):9.3f}"
        f"{rR[p]:10.4f}{m['eps = 0', -1][2][p]:12.4f}{dres[p]:+10.4f}{np.degrees(dR[p] - dL[p]):+10.3f}"
    )
print(
    f"  share of sum |dres| carried by the largest 2, 4, 8 offsets: "
    f"{share[1]:.2f}, {share[3]:.2f}, {share[7]:.2f}; sign of dres: {(dres < 0).sum()} negative, "
    f"{(dres > 0).sum()} positive, {(dres == 0).sum()} zero"
)
print()

# %% check 1: uniform field -- straight chords, residence = 2 sqrt(L² - b²)/v from both sides
chord = 2 * np.sqrt(np.maximum(L**2 - bs**2, 0)) / v
u_gap = max(np.abs(m["uniform", s][2] - chord).max() for s in sides)
print(
    f"check 1, uniform field: largest |res - 2 sqrt(L² - b²)/v| over both sides = {u_gap:.1e} s"
)
assert u_gap < 1e-9


# %% check 2: reflection in x -- eps = 0 and uniform give equal sides, eps -> -eps swaps them
def mirror_gap(k1, k2):
    """left launch of k1 against the reflected right launch of k2: exit t, y, far x, deflection, res"""
    (r1, s1), (r2, s2) = (run[k1], k1[1]), (run[k2], k2[1])
    return max(
        [gap(r1["t"], r2["t"]), gap(r1["y"], r2["y"])]
        + [gap(a1, a2) for a1, a2 in zip(measures(r1, s1), measures(r2, s2))]
    )


g_sym = max(mirror_gap((key, -1), (key, 1)) for key in ("uniform", "eps = 0"))
g_swap = max(
    mirror_gap(("eps = +0.75", -1), ("eps = -0.75", 1)),
    mirror_gap(("eps = -0.75", -1), ("eps = +0.75", 1)),
)
print(
    f"check 2, reflection x -> -x: uniform and eps = 0, left vs reflected right: largest gap in exit t, y, "
    f"far x, deflection, res = {g_sym:.1e}"
)
print(
    f"  eps = +0.75 left vs eps = -0.75 right reflected, and the reverse: {g_swap:.1e}"
)
assert g_sym < 1e-12 and g_swap < 1e-12

# %% check 3: reflection y -> -y -- the field is even in y, so b and -b mirror each other
g_y = 0.0
for k, r in run.items():
    far, defl, res = measures(r, k[1])
    g_y = max(
        g_y,
        gap(far, far[::-1]),
        gap(defl, -defl[::-1]),
        gap(res, res[::-1]),
        gap(r["t"], r["t"][::-1]),
    )
print(
    f"check 3, reflection y -> -y, every field and side: largest gap (b vs -b) in far x, deflection, res, "
    f"exit t = {g_y:.1e}"
)
assert g_y < 1e-12
print()

# %% check 4: step refinement on the asymmetric grid, both sides
print(f"check 4, step refinement, {asym}, all {2 * bs.size} launches; res in s")
print(
    f"  {'h (s)':>8}{'transmitted L, R':>18}{'mean res L':>12}{'mean res R':>12}{'mean dres':>12}"
    f"{'max |dres|':>12}{'max |change in dres| vs h/4':>29}"
)
ref = {}
for hh in (h, h / 2, h / 4):
    rr = {s: beam(*launch(bs, s), tilted(A, eps), h=hh) for s in sides}
    ref[hh] = {s: measures(rr[s], s) for s in sides}
for hh in (h, h / 2, h / 4):
    (fL, _, qL), (fR, _, qR) = ref[hh][-1], ref[hh][1]
    d4 = ref[h / 4][1][2] - ref[h / 4][-1][2]
    print(
        f"  {hh:8g}{(fL > 0).sum():12d}, {(fR > 0).sum():<5d}{qL.mean():12.5f}{qR.mean():12.5f}"
        f"{(qR - qL).mean():+12.5f}{np.abs(qR - qL).max():12.5f}{np.abs((qR - qL) - d4).max():29.5f}"
    )
assert all(
    ((ref[hh][s][0] > 0) == (ref[h][s][0] > 0)).all() for hh in ref for s in sides
)
avg = {
    hh: np.array(
        [
            ref[hh][-1][2].mean(),
            ref[hh][1][2].mean(),
            (ref[hh][1][2] - ref[hh][-1][2]).mean(),
        ]
    )
    for hh in ref
}
ratio = (avg[h] - avg[h / 2]) / (avg[h / 2] - avg[h / 4])
rich = 2 * avg[h / 4] - avg[h / 2]
print(
    f"  successive-change ratios (mean res L, R, dres): {', '.join(f'{x:.3f}' for x in ratio)} (2 for first order)"
)
print(
    f"  extrapolated 2E(h/4) - E(h/2): mean res L {rich[0]:.5f}, R {rich[1]:.5f}, mean dres {rich[2]:+.5f} s"
)
print()

# %% check 5: a finer symmetric grid -- does a left/right difference rest on one or two launches?
fr = {s: measures(beam(*launch(fine, s), tilted(A, eps)), s) for s in sides}
sub = np.isin(fine, bs)
assert sub.sum() == bs.size
g_sub = max(gap(fr[s][j][sub], m[asym, s][j]) for s in sides for j in range(3))
fd = fr[1][2] - fr[-1][2]
print(
    f"check 5, {fine.size} offsets at {fine[1] - fine[0]:.1f} µm spacing, {asym}, h = {h:g} s"
)
print(
    f"  transmitted: left {(fr[-1][0] > 0).sum()}/{fine.size}, right {(fr[1][0] > 0).sum()}/{fine.size}; "
    f"smallest far x {min(np.nanmin(fr[s][0]) for s in sides):.3f} µm"
)
print(
    f"  mean res L {fr[-1][2].mean():.5f}, R {fr[1][2].mean():.5f}, mean dres {fd.mean():+.5f} s; "
    f"dres < 0 at {(fd < 0).sum()}, > 0 at {(fd > 0).sum()}, = 0 at {(fd == 0).sum()} offsets"
)
print(
    f"  the {bs.size} coarse offsets inside this grid reproduce the main run to {g_sub:.1e}"
)
assert g_sub < 1e-12
print()

# %% check 6: reversal -- restart each exit with heading + pi, stop at the first outward crossing of r0
print(
    f"check 6, reversal, {asym}: every exit restarted with heading + pi and stopped at its first "
    f"outward crossing of r0 = {r0:g} µm; compared with the launch point and heading + pi"
)
print(
    f"  {'h (s)':>8}{'largest miss (µm)':>19}{'heading (deg)':>15}{'|res back - res out| (s)':>26}"
)
miss = []
for hh in (h, h / 2, h / 4):
    worst = np.zeros(3)
    for s in sides:
        fw = beam(*launch(bs, s), tilted(A, eps), h=hh)
        bk = beam(fw["x"], fw["y"], fw["theta"] + np.pi, tilted(A, eps), h=hh, r_out=r0)
        x0, y0, th0 = launch(bs, s)
        worst = np.maximum(
            worst,
            [
                np.hypot(bk["x"] - x0, bk["y"] - y0).max(),
                np.degrees(np.abs(wrap(bk["theta"] - th0 - np.pi))).max(),
                np.abs(bk["res"] - fw["res"]).max(),
            ],
        )
    miss.append(worst)
    print(f"  {hh:8g}{worst[0]:19.2e}{worst[1]:15.2e}{worst[2]:26.2e}")
miss = np.array(miss)
print(
    f"  ratios (miss, heading, res), h to h/2: {', '.join(f'{x:.2f}' for x in (miss[0] / miss[1]))}; "
    f"h/2 to h/4: {', '.join(f'{x:.2f}' for x in (miss[1] / miss[2]))} (2 for first order)"
)
spread = np.degrees(m[asym, -1][1])
print(
    f"  a beam that retraces the left beam backwards arrives from the right with headings 180 deg "
    f"{spread.min():+.1f}..{spread.max():+.1f} deg; the fresh right beam arrives at 180 deg at every offset"
)
assert (1.8 < miss[0] / miss[1]).all() and (miss[0] / miss[1] < 2.2).all()
print()

# %% extra: scale the amplitude down -- which differences survive at first order in A?
# along one straight chord both directions turn by the same total and spend the same time, so a
# first-order difference has to come from where along the chord the turning happens
print(
    f"extra, amplitude scan at eps = +{eps:g} (outside the main result): defl from the left, "
    "and right minus left"
)
print(
    f"  {'A (µm/s)':>9}{'max |defl| (deg)':>18}{'/ A':>8}{'mean dres (s)':>15}{'/ A':>9}"
    f"{'max |d defl| (deg)':>20}{'/ A²':>8}"
)
for Ak in (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0):
    (_, dl, ql), (_, dr, qr) = (
        measures(beam(*launch(bs, s), tilted(Ak, eps)), s) for s in sides
    )
    big, dq, dd = (
        np.degrees(np.abs(dl).max()),
        (qr - ql).mean(),
        np.degrees(np.abs(dr - dl).max()),
    )
    print(
        f"  {Ak:9g}{big:18.3f}{big / Ak:8.2f}{dq:+15.5f}{dq / Ak:+9.4f}{dd:20.4f}{dd / Ak**2:8.3f}"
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
gray, ink, grid = "#9c9a92", "#52514e", "#e6e5e0"
col = {-1: "#257de0", 1: "#f47230"}  # categorical slots 1-2, validated in Week 9
mk = {-1: "o", 1: "^"}
shade = LinearSegmentedColormap.from_list(
    "speed", ["#ffffff", "#a9a7a0"]
)  # light, so paths stay legible
ring = np.linspace(0, 2 * np.pi, 400)
fig = plt.figure(figsize=(12, 16), layout="constrained")
gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 0.8, 0.8])

# (a), (b): the two beams over the tilted field
vmap = tilted(A, eps)(xg, yg)
for j, side in enumerate(sides):
    ax = fig.add_subplot(gs[0, j])
    im = ax.imshow(
        vmap,
        extent=(-11, 11, -11, 11),
        origin="lower",
        cmap=shade,
        vmin=v,
        vmax=vmap.max(),
        interpolation="bilinear",
    )
    ax.contour(
        xg, yg, vmap, levels=[2.5, 3, 3.5, 4], colors=ink, linewidths=0.5, alpha=0.6
    )
    ax.plot(R * np.cos(ring), R * np.sin(ring), color=ink, lw=1.1)
    ax.plot(r0 * np.cos(ring), r0 * np.sin(ring), color=ink, lw=0.8, ls=(0, (3, 3)))
    ax.axvline(0, color=ink, lw=0.7, ls=(0, (1, 2)))
    r = run[asym, side]
    for p in range(bs.size):
        k = int(np.ceil(r["t"][p] / h)) + 1
        ax.plot(r["path"][:k, 0, p], r["path"][:k, 1, p], color=col[side], lw=1.0)
    ax.plot(*launch(bs, side)[:2], mk[side], color=col[side], ms=3)
    ax.set_aspect("equal")
    ax.set(xlim=(-11, 11), ylim=(-11, 11), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
    far = m[asym, side][0]
    ax.set_title(
        f"({'ab'[j]}) Beam from the {sides[side]}, heading {'+' if side < 0 else '−'}$x$, $\\varepsilon$ = +{eps:g}\n"
        f"Transmitted to the far half: {(far > 0).sum()}/{bs.size}; mean residence in $r$ < {L:g} µm: "
        f"{m[asym, side][2].mean():.3f} s"
    )
cb = fig.colorbar(im, ax=fig.axes[:2], shrink=0.8, pad=0.01)
cb.set_label("Propulsion speed $v_0$ (µm/s); contours at 2.5, 3, 3.5, 4")

# (c) residence per offset
ax = fig.add_subplot(gs[1, 0])
ax.plot(
    bs,
    chord,
    color=ink,
    lw=0.9,
    ls=(0, (3, 3)),
    label="Uniform field, $2\\sqrt{L^2-b^2}/v$",
)
ax.plot(
    bs,
    m["eps = 0", -1][2],
    "-",
    color=gray,
    lw=1.6,
    label="$\\varepsilon$ = 0, either side",
)
for side in sides:
    ax.plot(
        bs,
        m[asym, side][2],
        mk[side],
        color=col[side],
        ms=6,
        mfc="none" if side > 0 else col[side],
        label=f"$\\varepsilon$ = +{eps:g}, from the {sides[side]}",
    )
ax.set(xlabel="Launch offset $b$ (µm)", ylabel=f"Residence in $r$ < {L:g} µm (s)")
ax.grid(True, color=grid, lw=0.8)
ax.set_title("(c) Time the center spends inside the hill, per offset")
ax.legend(loc="lower center", fontsize=8.5, framealpha=0.95)

# (d) paired residence difference
ax = fig.add_subplot(gs[1, 1])
ax.axhline(0, color=ink, lw=0.8)
ax.plot(
    fine,
    fd,
    "-",
    color=ink,
    lw=0.9,
    label=f"$\\varepsilon$ = +{eps:g}, {fine.size} offsets at 0.1 µm",
)
ax.plot(
    bs,
    dres,
    "o",
    color=col[-1],
    ms=6,
    label=f"$\\varepsilon$ = +{eps:g}, {bs.size} offsets",
)
ax.plot(
    bs,
    m["eps = -0.75", 1][2] - m["eps = -0.75", -1][2],
    "s",
    mfc="none",
    mec=col[1],
    mew=1.2,
    ms=7,
    label=f"$\\varepsilon$ = −{eps:g}",
)
ax.plot(
    bs,
    m["eps = 0", 1][2] - m["eps = 0", -1][2],
    "-",
    color=gray,
    lw=1.6,
    label="$\\varepsilon$ = 0",
)
ax.set(
    xlabel="Launch offset $b$ (µm)",
    ylabel="Residence, right − left (s)",
    ylim=(-0.42, 0.62),
)
ax.grid(True, color=grid, lw=0.8)
ax.set_title(
    f"(d) Directional difference in residence at the same $b$\n"
    f"Offset mean {format(dres.mean(), '+.4f').replace('-', '−')} s ($\\varepsilon$ = +{eps:g}); "
    "$\\varepsilon$ → −$\\varepsilon$ reverses the sign"
)
ax.legend(loc="upper center", fontsize=8.5, ncol=2, framealpha=0.95)

# (e) exit deflection, both sides in the left launch's frame
ax = fig.add_subplot(gs[2, 0])
ax.axhline(0, color=ink, lw=0.8)
ax.plot(
    bs,
    np.degrees(m["eps = 0", -1][1]),
    "-",
    color=gray,
    lw=1.6,
    label="$\\varepsilon$ = 0, either side",
)
for side in sides:
    ax.plot(
        bs,
        np.degrees(m[asym, side][1]),
        mk[side],
        color=col[side],
        ms=6,
        mfc="none" if side > 0 else col[side],
        label=f"$\\varepsilon$ = +{eps:g}, from the {sides[side]}",
    )
ax.set(xlabel="Launch offset $b$ (µm)", ylabel="Exit heading change (deg)")
ax.grid(True, color=grid, lw=0.8)
ax.set_title(
    "(e) Deflection at first exit; right launches reflected in $x$\n"
    "> 0 is counterclockwise in the left launch's frame"
)
ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)

# (f) one offset: forward left path, its reversal, and the fresh right launch
p = np.argmax(np.abs(dres) * (bs > 0))
b1 = bs[p]
ax = fig.add_subplot(gs[2, 1])
ax.fill(L * np.cos(ring), L * np.sin(ring), fc=gray + "33", ec=gray, lw=0.8)
ax.plot(R * np.cos(ring), R * np.sin(ring), color=ink, lw=1.0)
fw = beam(*launch([b1], -1), tilted(A, eps), keep=True)
bk = beam(fw["x"], fw["y"], fw["theta"] + np.pi, tilted(A, eps), r_out=r0, keep=True)
rt = beam(*launch([b1], 1), tilted(A, eps), keep=True)
for tr, out_t, color, ls, lw, name in (
    (fw, fw["t"], col[-1], "-", 2.2, "From the left"),
    (bk, bk["t"], ink, (0, (2, 2)), 1.2, "Its exit reversed, heading + π"),
    (rt, rt["t"], col[1], "-", 1.6, "Fresh launch from the right"),
):
    k = int(np.ceil(out_t[0] / h)) + 1
    ax.plot(
        tr["path"][:k, 0, 0],
        tr["path"][:k, 1, 0],
        color=color,
        ls=ls,
        lw=lw,
        label=name,
    )
ax.set_aspect("equal")
ax.set(xlim=(-11, 11), ylim=(-6, 11), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
ax.grid(True, color=grid, lw=0.8)
ax.set_title(
    f"(f) $b$ = {b1:g} µm, $\\varepsilon$ = +{eps:g}: the left launch's exit, reversed, retraces its path;\n"
    "a fresh launch from the right at the same $b$, heading −$x$, takes a different path"
)
ax.legend(loc="lower center", fontsize=8.5, framealpha=0.95)

fig.suptitle(
    rf"Tilted speed hill $v_0$ = {v:g} + {A:g}$\,\max(1-r^2/L^2,0)^3(1+\varepsilon x/L)$ µm/s, "
    rf"$L$ = {L:g} µm; straight wiring, $\Omega_0$ = 0, no noise; launch $r$ = {r0:g} µm, exit $r$ = {R:g} µm",
    fontsize=11,
)
fig.savefig("figures/directional.png")
print("saved figures/directional.png")
