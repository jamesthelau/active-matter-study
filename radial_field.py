"""Week 8, does a radial speed hill keep launches out of the central disk, and what does it cost at exit
Field v0(r) = v + A max(1 - (r/rf)^2, 0)^3, rf = 6 µm, A = 0, 1, 2 µm/s. Fastest at the center,
back to the background v for r >= rf, so every launch and every exit happens at speed v.
Straight wiring, noise off, Omega0 = 0 and ±0.1 rad/s. Geometry, solver, event rules and
matched controls are Week 7's: run, events and compare are copied unchanged from
radial_setup.py, since importing that file would rerun Week 7 and redraw its figure.

Q1  which of the 32 launches change disk entry against their own uniform control?
Q2  at first exit, how far do heading, exit time and exit point move?
Checks: A = 0 through the field code, the mirror (b, Omega0) to (-b, -Omega0), halved h;
plus b = 0, Omega0 = 0 kept outside the 32-launch totals.

Units µm, s, rad. The profile and amplitudes are illustrative, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% parameters: Week 7's, plus the field
v = 2.0  # µm/s, background speed
W = 1.0  # µm
Cw = 1  # straight wiring
a = 2.0  # µm, central disk
R = 10.0  # µm, observation boundary
w0 = 0.1  # rad/s
h = 0.01  # s
T = 30.0  # s
bs = np.arange(-7.75, 8, 0.5)  # µm, the 32 Week 7 offsets
rf = 6.0  # µm, field edge; nodes at the boundary sit at r >= 9.5, well outside
amps = (0.0, 1.0, 2.0)  # µm/s
ws = (0.0, w0, -w0)


def uniform(x, y):
    return np.full_like(x, v)


def hill(A):
    """radial field of amplitude A (µm/s) as a function of node position"""

    def field(x, y):
        return v + A * np.maximum(1 - (x**2 + y**2) / rf**2, 0) ** 3

    return field


# copied from radial_setup.py, code + docstrings unchanged
def run(b, w, h=h, T=T, field=uniform):
    """forward Euler, all launches at once; b, w = offset + Omega0 per launch.
    x, y, theta [i, p] of launch p at t[i]"""
    b = np.atleast_1d(np.asarray(b, float))
    w = np.broadcast_to(w, b.shape)
    assert np.all(np.abs(b) < R), "launch needs |b| < R"
    steps = round(T / h)
    assert abs(steps * h - T) < 1e-9, f"{T} s is not a whole number of {h} s steps"
    t = h * np.arange(steps + 1)
    x = np.zeros((steps + 1, b.size))
    y = np.zeros_like(x)
    th = np.zeros_like(x)
    x[0], y[0] = -np.sqrt(R**2 - b**2), b
    for i in range(steps):
        c, s = np.cos(th[i]), np.sin(th[i])
        vL = field(
            x[i] - W / 2 * s, y[i] + W / 2 * c
        )  # left node r + (W/2) n, n = (-sin, cos)
        vR = field(x[i] + W / 2 * s, y[i] - W / 2 * c)
        x[i + 1] = x[i] + h * (vL + vR) / 2 * c
        y[i + 1] = y[i] + h * (vL + vR) / 2 * s
        th[i + 1] = th[i] + h * (w + Cw * (vR - vL) / W)
    return t, x, y, th


def events(t, x, y, th):
    """one launch -> (entry time or None, closest approach, (t, x, y, theta) at first exit or None).
    Euler moves in a straight line each step -> crossings solved exactly on each segment"""
    px, py, dx, dy = x[:-1], y[:-1], np.diff(x), np.diff(y)
    A = dx**2 + dy**2
    B = px * dx + py * dy  # < 0 while moving toward the center
    # |p + s d| = R: launch sits on the smaller root -> only the larger root, s in (0, 1], is an exit
    disc = B**2 - A * (px**2 + py**2 - R**2)
    s = (-B + np.sqrt(np.maximum(disc, 0))) / A
    hit = np.flatnonzero((disc > 0) & (s > 0) & (s <= 1))
    n, f, out = len(px), 1.0, None
    if hit.size:
        i = hit[0]
        f = s[i]
        n = i + 1  # observed segments 0..i, last one cut at the exit
        out = (
            t[i] + f * (t[i + 1] - t[i]),
            px[i] + f * dx[i],
            py[i] + f * dy[i],
            th[i] + f * (th[i + 1] - th[i]),
        )  # heading interpolated to the exit time, like position
    # closest approach over the observed path only
    sc = np.clip(-B[:n] / A[:n], 0, 1)
    sc[-1] = min(sc[-1], f)
    d = np.hypot(px[:n] + sc * dx[:n], py[:n] + sc * dy[:n])
    t_in = None
    if d.min() < a:  # first segment reaching r < a, entered at its smaller root
        k = np.flatnonzero(d < a)[0]
        s1 = (-B[k] - np.sqrt(B[k] ** 2 - A[k] * (px[k] ** 2 + py[k] ** 2 - a**2))) / A[
            k
        ]
        t_in = t[k] + max(s1, 0) * (t[k + 1] - t[k])
    return t_in, d.min(), out


def compare(ev, ctrl):
    """outgoing difference vs the matched control at each one's first exit:
    (heading difference wrapped to [-pi, pi), exit time difference); nan if either has no exit"""
    if ev[2] is None or ctrl[2] is None:
        return np.nan, np.nan
    return (ev[2][3] - ctrl[2][3] + np.pi) % (2 * np.pi) - np.pi, ev[2][0] - ctrl[2][0]


def paired(evs, cevs, w):
    """field runs vs their controls, launch by launch: entered, closest approach, wrapped dtheta,
    dt, distance between exit points, field turning Phi = theta_exit - Omega0 t_exit (unwrapped)"""
    rows = []
    for ev, c in zip(evs, cevs):
        dth, dt = compare(ev, c)
        both = ev[2] is not None and c[2] is not None
        d = np.hypot(ev[2][1] - c[2][1], ev[2][2] - c[2][2]) if both else np.nan
        phi = ev[2][3] - w * ev[2][0] if ev[2] is not None else np.nan
        rows.append((ev[0] is not None, ev[1], dth, dt, d, phi))
    return [np.array(col) for col in zip(*rows)]


def blist(b):
    return ", ".join(f"{x:g}" for x in b) if len(b) else "none"


print("radial speed hill vs matched uniform controls, noise off")
print(
    f"  v0(r) = {v:g} + A max(1 - (r/{rf:g})², 0)³ µm/s, A = {', '.join(f'{A:g}' for A in amps)} µm/s; "
    f"W = {W:g} µm, Cw = {Cw:+d}"
)
print(
    f"  disk r < {a:g} µm, boundary r = {R:g} µm, h = {h:g} s, limit {T:g} s; "
    f"{bs.size} offsets b = {bs[0]:g}..{bs[-1]:g} µm, Omega0 = 0, ±{w0:g} rad/s"
)
print()

# %% prediction, stated before the first run: one state on the inward approach
# center (-4, 0.5), heading +x, Omega0 = 0; nodes at (-4, 1) and (-4, 0), r = 4.12 and 4.00 µm,
# both inside rf, where v0 falls with r; the right (inner) node reads faster, so with
# Cw = +1 the rate (vR - vL)/W is positive: counterclockwise, i.e. up and away from the disk
xs, ys, ths = -4.0, 0.5, 0.0
nx, ny = -np.sin(ths), np.cos(ths)
print(
    f"prediction check, center ({xs:g}, {ys:g}) µm, heading 0, Omega0 = 0; "
    f"left node r = {np.hypot(xs + W / 2 * nx, ys + W / 2 * ny):.3f} µm, "
    f"right node r = {np.hypot(xs - W / 2 * nx, ys - W / 2 * ny):.3f} µm"
)
for A in amps[1:]:
    vL = hill(A)(xs + W / 2 * nx, ys + W / 2 * ny)
    vR = hill(A)(xs - W / 2 * nx, ys - W / 2 * ny)
    rate = Cw * (vR - vL) / W
    assert rate > 0, "prediction failed: expected counterclockwise turn"
    print(
        f"  A = {A:g} µm/s: vL = {vL:.6f}, vR = {vR:.6f} µm/s, turning rate {rate:+.6f} rad/s "
        "(counterclockwise, away from the axis and the disk)"
    )
print()

# %% every launch, every field setting, every control
ctrl, cpath = {}, {}
ev, path, res = {}, {}, {}
for w in ws:
    t, x, y, th = run(bs, w)
    cpath[w] = x, y, th
    ctrl[w] = [events(t, x[:, p], y[:, p], th[:, p]) for p in range(bs.size)]
    for A in amps:
        t, x, y, th = run(bs, w, field=hill(A))
        path[A, w] = x, y, th
        ev[A, w] = [events(t, x[:, p], y[:, p], th[:, p]) for p in range(bs.size)]
        res[A, w] = paired(ev[A, w], ctrl[w], w)

# Q1 + Q2 summary; every launch stays in the denominator, magnitudes so signs cannot cancel
print(
    f"Q1 + Q2 summary: fractions are of the {bs.size} tested offsets; dθ = field minus control exit "
    "heading, wrapped; d = distance between the two exit points"
)
print(
    f"  {'Omega0':>7}{'A':>7}{'enter':>7}{'control':>9}{'now avoid':>11}{'now enter':>11}{'no exit':>9}"
    f"{'pairs':>7}{'mean |dθ|':>11}{'max |dθ|':>10}{'at b':>7}{'mean |dt|':>11}{'max |dt|':>10}"
    f"{'mean d':>8}{'max d':>7}"
)
print(
    f"  {'(rad/s)':>7}{'(µm/s)':>7}{'':>54}{'(deg)':>11}{'(deg)':>10}{'(µm)':>7}{'(s)':>11}{'(s)':>10}"
    f"{'(µm)':>8}{'(µm)':>7}"
)
change = {}
for w in ws:
    cin = np.array([c[0] is not None for c in ctrl[w]])
    for A in amps:
        enter, close, dth, dt, d, phi = res[A, w]
        noexit = [b for b, e in zip(bs, ev[A, w]) if e[2] is None]
        ok = ~np.isnan(dth)
        change[A, w] = bs[cin & ~enter], bs[~cin & enter], noexit
        p = np.nanargmax(np.abs(dth))
        at = f"{bs[p]:g}" if dth[p] else "-"
        n = bs.size
        print(
            f"  {format(w, '+g') if w else '0':>7}{A:7g}{enter.sum():4d}/{n}{cin.sum():6d}/{n}"
            f"{(cin & ~enter).sum():8d}/{n}{(~cin & enter).sum():8d}/{n}{len(noexit):6d}/{n}{ok.sum():7d}"
            f"{np.degrees(np.abs(dth[ok]).mean()):11.2f}{np.degrees(abs(dth[p])):10.2f}{at:>7}"
            f"{np.abs(dt[ok]).mean():11.3f}{np.abs(dt[ok]).max():10.3f}{d[ok].mean():8.3f}{d[ok].max():7.3f}"
        )
print(
    "  launches that change entry status, by offset b (µm); every run exits before the time limit "
    "unless listed"
)
for w in ws:
    for A in amps[1:]:
        lost, new, noexit = change[A, w]
        print(
            f"    Omega0 = {format(w, '+g') if w else '0'}, A = {A:g}: control entrants now avoiding: "
            f"{blist(lost)}; control misses now entering: {blist(new)}; no exit by {T:g} s: {blist(noexit)}"
        )
print(
    "  where the heading change falls: mean |dθ| (deg) over control entrants / control misses"
)
for w in ws:
    cin = np.array([c[0] is not None for c in ctrl[w]])
    parts = [
        f"A = {A:g}: {np.degrees(np.nanmean(np.abs(res[A, w][2][cin]))):.2f} / "
        f"{np.degrees(np.nanmean(np.abs(res[A, w][2][~cin]))):.2f}"
        for A in amps[1:]
    ]
    print(
        f"    Omega0 = {format(w, '+g') if w else '0'} ({cin.sum()} entrants, {(~cin).sum()} misses): "
        + "; ".join(parts)
    )

# where the heading change comes from: dθ = Omega0 dt + Phi (unwrapped), Phi = the field's own turning
split = max(
    np.nanmax(np.abs(res[A, w][2] - (w * res[A, w][3] + res[A, w][5])))
    for A in amps
    for w in ws
)
lat = max(e[2][0] for A in amps for w in ws for e in ev[A, w])
dd = np.concatenate([res[A, w][4] for A in amps[1:] for w in ws])
qq = np.degrees(np.abs(np.concatenate([res[A, w][2] for A in amps[1:] for w in ws])))
big = qq > 1
print(
    f"  dθ = Omega0 dt + Phi holds for every pair to {split:.1e} rad, so no heading difference was wrapped; "
    f"latest exit {lat:.3f} s"
)
print(
    f"  exit-point shift d vs |dθ|: d/|dθ| = {(dd[big] / qq[big]).min():.3f}..{(dd[big] / qq[big]).max():.3f} µm/deg "
    f"over the {big.sum()} field pairs with |dθ| > 1 deg; largest d among the rest {dd[~big].max():.3f} µm"
)
print()

# paired results for inspection, one table per chirality; A = 0 left out (all zero, see the checks)
for w in ws:
    print(
        f"paired results, Omega0 = {format(w, '+g') if w else '0'} rad/s: y = center enters r < a; "
        "closest + d in µm, dθ + Phi in deg, dt in s; Phi = theta_exit - Omega0 t_exit, so -0.000 is rounding"
    )
    head = f"{'in':>4}{'closest':>9}{'dθ':>9}{'dt':>8}{'d':>8}{'Phi':>9}"
    print(
        f"  {'':7}{'control':>14}  "
        + "".join(f"  {'A = ' + format(A, 'g') + ' µm/s':^47}" for A in amps[1:])
    )
    print(f"  {'b (µm)':>7}{'in':>5}{'closest':>9}  " + f"  {head}" * 2)
    for p, b in enumerate(bs):
        c = ctrl[w][p]
        row = f"  {b:7g}{'y' if c[0] is not None else '-':>5}{c[1]:9.3f}  "
        for A in amps[1:]:
            enter, close, dth, dt, d, phi = res[A, w]
            row += (
                f"  {'y' if enter[p] else '-':>4}{close[p]:9.3f}{np.degrees(dth[p]):9.3f}{dt[p]:8.3f}"
                f"{d[p]:8.3f}{np.degrees(phi[p]):9.3f}"
            )
        print(row)
    print()

# %% check 1: A = 0 through hill(), not uniform(), must give the controls bit for bit
z_path = max(np.abs(path[0.0, w][k] - cpath[w][k]).max() for w in ws for k in range(3))
z_out = max(np.nanmax(np.abs(res[0.0, w][j])) for w in ws for j in (2, 3, 4))
z_cls = all(
    (res[0.0, w][0] == np.array([c[0] is not None for c in ctrl[w]])).all() for w in ws
)
print(
    f"check 1, A = 0 through the radial-field code: largest |field run - control| over x, y, theta at every step "
    f"of all {3 * bs.size} launches = {z_path:g}"
)
print(f"  entry identical: {z_cls}; largest |dθ|, |dt|, d = {z_out:g}")
assert z_path == 0 and z_out == 0 and z_cls

# %% check 2: mirror; bs is symmetric, so reversing the launch order maps b to -b
mir_path, mir_out = 0.0, 0.0
for A in amps:
    for w in ws:
        x, y, th = path[A, w]
        xm, ym, thm = (q[:, ::-1] for q in path[A, -w])
        mir_path = max(
            mir_path, np.abs(x - xm).max(), np.abs(y + ym).max(), np.abs(th + thm).max()
        )
        e1, c1, q1, t1, d1, _ = res[A, w]
        e2, c2, q2, t2, d2, _ = (col[::-1] for col in res[A, -w])
        assert (e1 == e2).all(), "mirror changed an entry"
        mir_out = max(
            mir_out,
            np.abs(c1 - c2).max(),
            np.abs(q1 + q2).max(),
            np.abs(t1 - t2).max(),
            np.abs(d1 - d2).max(),
        )
print(
    f"check 2, mirror (b, Omega0) to (-b, -Omega0), all amplitudes: largest |x - x'|, |y + y'|, |theta + theta'| "
    f"= {mir_path:.1e}"
)
print(
    f"  same entry everywhere; largest |closest - closest'|, |dθ + dθ'|, |dt - dt'|, |d - d'| = {mir_out:.1e}"
)
assert mir_path < 1e-12 and mir_out < 1e-12

# %% check 3: halve h (twice) for the launch nearest to flipping in each setting + the largest disturbance
# Omega0 = -0.1 is the exact mirror of +0.1, so only 0 and +0.1 are refined one by one
picks = []
for A in amps[1:]:
    for w in ws[:2]:
        p = np.argmin(np.abs(res[A, w][1] - a))
        picks.append((A, w, p, "smallest margin"))
A, w, p = max(
    ((A, w, p) for A in amps[1:] for w in ws for p in range(bs.size)),
    key=lambda k: abs(res[k[0], k[1]][2][k[2]]),
)
picks.append((A, w, p, "largest |dθ|"))
print(
    "check 3, step refinement; control rerun at the same h; closest + d in µm, dθ in deg, dt in s"
)
print(
    f"  {'launch':<46}{'h (s)':>8}{'ctrl in':>8}{'in':>4}{'closest':>10}{'margin':>9}{'dθ':>10}{'dt':>9}{'d':>8}"
)
worst, ratios = 0.0, []
for A, w, p, why in picks:
    b = bs[p]
    vals = []
    for k, hh in enumerate((h, h / 2, h / 4)):
        t, x, y, th = run(b, w, h=hh, field=hill(A))
        e = events(t, x[:, 0], y[:, 0], th[:, 0])
        t, x, y, th = run(b, w, h=hh)
        c = events(t, x[:, 0], y[:, 0], th[:, 0])
        enter, close, dth, dt, d, _ = (q[0] for q in paired([e], [c], w))
        vals.append((c[0] is not None, enter, close, dth, dt, d))
        label = (
            f"{why}: A = {A:g}, Omega0 = {format(w, '+g') if w else '0'}, b = {b:g}"
            if k == 0
            else ""
        )
        print(
            f"  {label:<46}{hh:8g}{'y' if c[0] is not None else '-':>8}{'y' if enter else '-':>4}"
            f"{close:10.4f}{close - a:+9.4f}{np.degrees(dth):10.3f}{dt:9.4f}{d:8.4f}"
        )
    vals = np.array(vals, float)
    assert (vals[:, :2] == vals[0, :2]).all(), (
        "entry classification changed under refinement"
    )
    step1, step2 = np.abs(vals[1, 2:] - vals[0, 2:]), np.abs(vals[2, 2:] - vals[1, 2:])
    worst = max(worst, step1[0] / abs(vals[0, 2] - a))
    ratios += list(step1 / step2)
print(
    f"  closest-approach change from h to h/2: at most {100 * worst:.1f}% of that launch's margin"
)
print(
    f"  (change h to h/2) / (change h/2 to h/4) over closest, dθ, dt, d: {min(ratios):.3f}..{max(ratios):.3f} "
    "(2 for first-order error)"
)

# whole grid at h/2: does any classification or summary number move?
moved, dsum = 0, [0.0, 0.0, 0.0]
for w in ws:
    t, x, y, th = run(bs, w, h=h / 2)
    c2 = [events(t, x[:, p], y[:, p], th[:, p]) for p in range(bs.size)]
    moved += sum((c[0] is None) != (cc[0] is None) for c, cc in zip(ctrl[w], c2))
    for A in amps[1:]:
        t, x, y, th = run(bs, w, h=h / 2, field=hill(A))
        r2 = paired(
            [events(t, x[:, p], y[:, p], th[:, p]) for p in range(bs.size)], c2, w
        )
        moved += int((r2[0] != res[A, w][0]).sum())
        for j, q in enumerate((2, 3, 4)):
            dsum[j] = max(
                dsum[j], abs(np.abs(r2[q]).mean() - np.abs(res[A, w][q]).mean())
            )
print(
    f"  whole grid at h/2: {moved} of {3 * bs.size + 6 * bs.size} entry classifications change "
    f"(controls + A = 1, 2); summary means move by at most {np.degrees(dsum[0]):.3f} deg (|dθ|), "
    f"{dsum[1]:.4f} s (|dt|), {dsum[2]:.4f} µm (d)"
)
assert moved == 0 and 1.8 < min(ratios) and max(ratios) < 2.2
print()

# %% extra: b = 0, Omega0 = 0, outside the 32-launch totals
# nodes at y = ±W/2 have equal r, so vL = vR exactly and the path should stay on the axis;
# exit time then = integral of dx / v0(sqrt(x² + W²/4)) from -R to R; Euler's first-order term in
# that time is (h/2) ln(v at exit / v at launch) = 0 here, so the gap is second order, far below h
t, x, y, th = run(0.0, 0.0)
c0 = events(t, x[:, 0], y[:, 0], th[:, 0])
xq = np.linspace(-R, R, 400_001)
print(
    f"extra, b = 0, Omega0 = 0 (not in the totals): control exits at {c0[2][0]:.6f} s"
)
for A in amps[1:]:
    t, x, y, th = run(0.0, 0.0, field=hill(A))
    e = events(t, x[:, 0], y[:, 0], th[:, 0])
    tq = np.trapezoid(1 / hill(A)(xq, W / 2), xq)
    print(
        f"  A = {A:g}: largest |y| {np.abs(y).max():g} µm, |theta| {np.abs(th).max():g} rad over all steps; "
        f"enters at {e[0]:.4f} s, closest {e[1]:.1e} µm; exit at ({e[2][1]:.6f}, {e[2][2]:g}) µm, heading {e[2][3]:g}"
    )
    print(
        f"    exit at {e[2][0]:.6f} s (dt = {e[2][0] - c0[2][0]:+.4f} s); quadrature {tq:.6f} s, "
        f"Euler - quadrature {e[2][0] - tq:+.1e} s"
    )
    assert np.abs(y).max() == 0 and np.abs(th).max() == 0 and e[0] is not None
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
gray, light, dark, flip, ink = "#9c9a92", "#6aabf1", "#0f4a96", "#f47230", "#52514e"
shade = {1.0: light, 2.0: dark}
mk = {1.0: "s", 2.0: "D"}
ring = np.linspace(0, 2 * np.pi, 400)

fig = plt.figure(figsize=(12, 14.8), layout="constrained")
gs = fig.add_gridspec(
    4, 2, height_ratios=[1.35, 0.05, 0.75, 0.75]
)  # row 1 holds the path legend
for j, w in enumerate(ws[:2]):
    tag = format(w, "+g") + " rad/s" if w else "0"
    ax = fig.add_subplot(gs[0, j])
    ax.fill(
        rf * np.cos(ring),
        rf * np.sin(ring),
        fc=light + "26",
        ec="none",
        label=f"Field region, $r$ < {rf:g} µm",
    )
    ax.fill(
        a * np.cos(ring),
        a * np.sin(ring),
        fc=ink + "1f",
        ec=ink,
        lw=1.1,
        label=f"Central disk, $r$ < {a:g} µm",
    )
    ax.plot(
        R * np.cos(ring),
        R * np.sin(ring),
        color=ink,
        lw=1.1,
        label=f"Boundary, $r$ = {R:g} µm",
    )
    flipped = set(change[2.0, w][0]) | set(change[2.0, w][1])
    for p, b in enumerate(bs):
        for (x, y, _), e, c, lw, z in (
            (cpath[w], ctrl[w][p], gray, 0.8, 1),
            (
                path[2.0, w],
                ev[2.0, w][p],
                flip if b in flipped else dark,
                1.6 if b in flipped else 1.0,
                3 if b in flipped else 2,
            ),
        ):
            k = (
                int(np.ceil(e[2][0] / h)) + 1 if e[2] else len(x)
            )  # stored points to just past the exit
            ax.plot(x[:k, p], y[:k, p], color=c, lw=lw, zorder=z)
    ax.plot([], [], color=gray, lw=0.8, label="Uniform control")
    ax.plot([], [], color=dark, lw=1.0, label="Field run, $A$ = 2 µm/s")
    ax.plot([], [], color=flip, lw=1.6, label="Field run, entry differs from control")
    ax.set_aspect("equal")
    ax.set(xlim=(-11, 11), ylim=(-11, 11), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
    ax.grid(True, color="#e6e5e0", lw=0.8)
    n_in = res[2.0, w][0].sum()
    ax.set_title(
        f"({'ab'[j]}) $\\Omega_0$ = {tag}: $A$ = 2 µm/s vs matched controls\n"
        f"Entering: {n_in}/{bs.size} with field, "
        f"{sum(c[0] is not None for c in ctrl[w])}/{bs.size} control"
    )
    top = ax.get_legend_handles_labels()  # same for both panels, drawn once below them

    # closest approach per launch: below the a line means the center entered
    ax = fig.add_subplot(gs[2, j])
    ax.axhline(a, color=ink, lw=1.0)
    ax.text(
        bs[-1],
        a + 0.12,
        f"$a$ = {a:g} µm: entry below",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=ink,
    )
    ax.plot(
        bs,
        [c[1] for c in ctrl[w]],
        "o-",
        color=gray,
        lw=1,
        ms=4,
        label="Uniform control",
    )
    for A in amps[1:]:
        enter, close = res[A, w][:2]
        ax.plot(
            bs,
            close,
            mk[A] + "-",
            color=shade[A],
            lw=1,
            ms=4,
            label=f"$A$ = {A:g} µm/s",
        )
        flipped = np.isin(bs, np.concatenate([change[A, w][0], change[A, w][1]]))
        ax.plot(
            bs[flipped],
            close[flipped],
            "o",
            ms=10,
            mfc="none",
            mec=flip,
            mew=1.4,
            zorder=4,
        )
    ax.plot(
        [],
        [],
        "o",
        ms=10,
        mfc="none",
        mec=flip,
        mew=1.4,
        label="Entry differs from control",
    )
    ax.set(xlabel="Launch offset $b$ (µm)", ylabel="Closest approach (µm)", ylim=(0, 9))
    ax.grid(True, color="#e6e5e0", lw=0.8)
    ax.set_title(
        f"({'cd'[j]}) $\\Omega_0$ = {tag}: closest approach of the center\n"
        f"Entering: control {sum(c[0] is not None for c in ctrl[w])}/{bs.size}, "
        + ", ".join(f"$A$ = {A:g}: {res[A, w][0].sum()}/{bs.size}" for A in amps[1:])
    )
    if j == 0:
        ax.legend(loc="upper center", fontsize=8.5, ncol=2, framealpha=0.95)

    # signed exit-heading change; the magnitudes are in the titles
    ax = fig.add_subplot(gs[3, j])
    ax.axhline(0, color=ink, lw=0.8)
    for A in amps[1:]:
        dth = np.degrees(res[A, w][2])
        ax.plot(
            bs, dth, mk[A] + "-", color=shade[A], lw=1, ms=4, label=f"$A$ = {A:g} µm/s"
        )
        flipped = np.isin(bs, np.concatenate([change[A, w][0], change[A, w][1]]))
        ax.plot(
            bs[flipped],
            dth[flipped],
            "o",
            ms=10,
            mfc="none",
            mec=flip,
            mew=1.4,
            zorder=4,
        )
    ax.set(
        xlabel="Launch offset $b$ (µm)",
        ylabel=r"Exit heading change $\Delta\theta$ (deg)",
        ylim=(-75, 75),
    )
    ax.grid(True, color="#e6e5e0", lw=0.8)
    ax.set_title(
        f"({'ef'[j]}) $\\Omega_0$ = {tag}: field run minus control, at each first exit\n"
        "Mean $|\\Delta\\theta|$: "
        + ", ".join(
            f"{np.degrees(np.abs(res[A, w][2]).mean()):.1f}° ($A$ = {A:g})"
            for A in amps[1:]
        )
        + "; $\\Delta\\theta$ > 0 is counterclockwise"
    )
    if j == 0:
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
lax = fig.add_subplot(gs[1, :])
lax.axis("off")
lax.legend(*top, loc="center", ncol=6, fontsize=8.5, frameon=False)
fig.suptitle(
    rf"Radial speed hill $v_0(r)$ = {v:g} + $A\,\max(1-(r/{rf:g})^2,0)^3$ µm/s, straight wiring, "
    rf"no noise; $\Omega_0$ = −{w0:g} rad/s is the exact mirror image of (b), (d), (f)",
    fontsize=11,
)
fig.savefig("figures/radial_field.png")
print("saved figures/radial_field.png")
