"""week 7launch geometry, event rules + matched controls for the radial-field study
Uniform field, noise off, same finite-node model + forward
Euler as trajectory.py (re-entered, vectorized over launches). Fixes what Week 8 compares:
- launch where the line y = b meets the boundary circle r = R: x0 = -sqrt(R² - b²), heading +x
- central disk r < a = measurement region only, paths pass through. entry = center strictly inside,
  so a tangent path is not an entry
- first exit = first outward crossing of r = R at t > 0; the launch is an inward crossing, never an exit
- no exit by the time limit -> kept + reported as none, never dropped
- outcomes: entered or not (+ closest approach), and the wrapped exit-heading difference vs a
  matched uniform-field control (same b, heading, background speed, Omega0, W, h, time limit)
Checks: straight paths vs the rule |b| < a, free circles vs the analytic circle, a mirror pair,
step refinement.

Units µm, s, rad; illustrative values, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% parameters (fixed in advance of any run)
v = 2.0  # µm/s, uniform speed = background speed of the Week 8 field
W = 1.0  # µm
Cw = 1  # straight wiring; no effect in a uniform field
a = 2.0  # µm, central disk radius
R = 10.0  # µm, observation boundary, same center
w0 = 0.1  # rad/s, chiral runs use ±w0 -> free radius v / w0 = 20 µm = 2R
h = 0.01  # s
T = 30.0  # s, time limit, ~3x the slowest uniform-field exit (10.5 s)
bs = np.arange(-7.75, 8, 0.5)  # µm, Week 8 offsets: 32, symmetric, none on |b| = a


def uniform(x, y):
    return np.full_like(x, v)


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


def exact(b, w):
    """analytic events for the free path from the launch: line if w = 0, else circle radius v/|w|.
    -> (entry time or None, closest approach, (t, x, y, theta) at first exit)"""
    x0 = -np.sqrt(R**2 - b**2)
    if w == 0:
        t_in = (-np.sqrt(a**2 - b**2) - x0) / v if abs(b) < a else None
        return t_in, abs(b), (-2 * x0 / v, -x0, b, 0.0)
    rho = v / w  # signed; center (x0, b + rho) on the left of the heading for w > 0
    c, al = np.hypot(x0, b + rho), np.arctan2(b + rho, x0)
    period = 2 * np.pi / abs(w)

    def times(rad):
        # |r|² = c² + rho² + 2 rho c sin(w t - al) = rad², both roots on the first lap
        q = (rad**2 - c**2 - rho**2) / (2 * rho * c)
        return np.sort(
            np.array([al + np.arcsin(q), al + np.pi - np.arcsin(q)]) / w % period
        )

    rmin = abs(c - abs(rho))
    t_in = times(a)[0] if rmin < a else None
    # other root at r = R is the launch: t = 0, or one period after rounding
    te = max(times(R), key=lambda tt: min(tt, period - tt))
    return (
        t_in,
        rmin,
        (te, x0 + rho * np.sin(w * te), b + rho * (1 - np.cos(w * te)), w * te),
    )


def compare(ev, ctrl):
    """outgoing difference vs the matched control at each one's first exit:
    (heading difference wrapped to [-pi, pi), exit time difference); nan if either has no exit"""
    if ev[2] is None or ctrl[2] is None:
        return np.nan, np.nan
    return (ev[2][3] - ctrl[2][3] + np.pi) % (2 * np.pi) - np.pi, ev[2][0] - ctrl[2][0]


def gap(ev, ex):
    """largest |found - analytic| over entry time, closest approach, exit t, x, y, theta"""
    assert (ev[0] is None) == (ex[0] is None), "entry differs from the analytic path"
    g = [abs(ev[1] - ex[1])] + [abs(p - q) for p, q in zip(ev[2], ex[2])]
    return max(g + ([abs(ev[0] - ex[0])] if ev[0] is not None else []))


def fmt(t_in):  # entry time or "none"
    return f"{t_in:.6f}" if t_in is not None else "none"


print("radial-study setup, uniform field, noise off: launch, events + matched controls")
print(
    f"  v = {v:g} µm/s, W = {W:g} µm, Cw = {Cw:+d}, disk r < {a:g} µm, boundary r = {R:g} µm, "
    f"h = {h:g} s, time limit {T:g} s"
)
print(
    f"  launch at (-sqrt(R² - b²), b) heading +x; chiral runs Omega0 = ±{w0:g} rad/s "
    f"-> free radius {v / w0:g} µm"
)
print(
    "  events use the vehicle center; each Euler step is a straight segment -> crossings solved per segment"
)
print()

# %% straight paths, Omega0 = 0, predicted from b + a alone
# line y = b, closest approach |b| at x = 0 -> enters iff |b| < a; |b| = a touches, not an entry
# entry at x = -sqrt(a² - b²); exit at (sqrt(R² - b²), b) after 2 sqrt(R² - b²) / v
tests = np.array([0.0, -1.0, 1.5, 1.99, 2.0, 2.01, 5.0, 9.0])
t, x, y, th = run(tests, 0.0)
sev = [events(t, x[:, p], y[:, p], th[:, p]) for p in range(tests.size)]
straight_gap = max(gap(ev, exact(b, 0.0)) for ev, b in zip(sev, tests))
r0 = np.hypot(x[0], y[0])
naive = [
    np.flatnonzero(np.hypot(x[:, p], y[:, p]) >= R)[0] * h for p in range(tests.size)
]

print(
    f"straight paths, Omega0 = 0, h = {h:g} s: rule enters iff |b| < a = {a:g} µm (tangent = no entry)"
)
print(
    f"  {'b (µm)':>7}{'rule':>6}{'found':>7}{'t in, pred (s)':>16}{'t in, found (s)':>17}"
    f"{'closest (µm)':>14}{'t exit, pred (s)':>18}{'t exit, found (s)':>19}{'exit heading (rad)':>20}"
)
for b, ev in zip(tests, sev):
    ex = exact(b, 0.0)
    print(
        f"  {b:7g}{'in' if abs(b) < a else 'out':>6}{'in' if ev[0] is not None else 'out':>7}"
        f"{fmt(ex[0]):>16}{fmt(ev[0]):>17}{ev[1]:14.6f}{ex[2][0]:18.6f}{ev[2][0]:19.6f}{ev[2][3]:20.1e}"
    )
print(
    f"  largest |found - predicted| over every event quantity: {straight_gap:.1e} (s, µm, rad)"
)

# crossing between stored points: coarse step, chord shorter than a step
hc, bc = 0.5, 1.995
t2, x2, y2, th2 = run(bc, 0.0, h=hc)
bev, bex = events(t2, x2[:, 0], y2[:, 0], th2[:, 0]), exact(bc, 0.0)
stored = np.hypot(x2[:, 0], y2[:, 0]).min()
print(
    f"  between stored points, h = {hc:g} s (step {v * hc:g} µm), b = {bc:g} µm, chord through the disk "
    f"{2 * np.sqrt(a**2 - bc**2):.4f} µm:"
)
print(
    f"    nearest stored point {stored:.4f} µm from the center -> a stored-point test finds no entry"
)
print(
    f"    segment test: entry at {fmt(bev[0])} s (pred {fmt(bex[0])}), closest {bev[1]:.6f} µm, "
    f"largest |found - pred| {gap(bev, bex):.1e}"
)
print(
    f"  launch on the boundary: largest |r - R| at t = 0 is {abs(r0 - R).max():.1e} µm; "
    f"'first stored r >= R' would exit every launch at t = {max(naive):g} s"
)
print(
    f"    outward-crossing rule: earliest first exit {min(ev[2][0] for ev in sev):.6f} s "
    "(b = 9 µm, short chord)"
)
print()

# %% free circles, Omega0 != 0, vs the analytic circle
# center (x0, b + rho), rho = v/Omega0 signed -> closest approach |sqrt(R² + rho² + 2 b rho) - |rho||
cases = [(0.0, w0), (-1.5, w0), (1.5, -w0), (1.5, w0), (-4.25, w0), (0.0, 0.8)]
cb, cw = np.array(cases).T
t, x, y, th = run(cb, cw)
cev = [events(t, x[:, p], y[:, p], th[:, p]) for p in range(cb.size)]
circle_gap = []
print(
    f"free circles, h = {h:g} s, vs the analytic circle; t in s, closest in µm, heading + exit angle in deg"
)
print(
    f"  {'b (µm)':>7}{'Omega0':>8}{'pred':>6}{'found':>7}{'t in, pred':>12}{'t in, found':>13}"
    f"{'closest, pred':>15}{'closest, found':>16}{'t exit, pred':>14}{'t exit, found':>15}"
    f"{'heading, pred':>15}{'found':>9}{'exit angle':>12}{'largest gap':>13}"
)
for (b, w), ev in zip(cases, cev):
    ex = exact(b, w)
    circle_gap.append(gap(ev, ex))
    print(
        f"  {b:7g}{w:+8g}{'in' if ex[0] is not None else 'out':>6}{'in' if ev[0] is not None else 'out':>7}"
        f"{fmt(ex[0]):>12}{fmt(ev[0]):>13}{ex[1]:15.6f}{ev[1]:16.6f}{ex[2][0]:14.6f}{ev[2][0]:15.6f}"
        f"{np.degrees(ex[2][3]):15.4f}{np.degrees(ev[2][3]):9.4f}"
        f"{np.degrees(np.arctan2(ev[2][2], ev[2][1])):12.2f}{circle_gap[-1]:13.1e}"
    )
print(
    "  largest gap = largest |found - pred| over all event quantities (s, µm, rad); Euler's own error"
)
print(
    f"  Omega0 = 0.8: Week 2's reference circle, radius {v / 0.8:g} µm, never nears the disk "
    "+ exits on the launch side"
)
mir = max(
    np.abs(x[:, 1] - x[:, 2]).max(),
    np.abs(y[:, 1] + y[:, 2]).max(),
    np.abs(th[:, 1] + th[:, 2]).max(),
)
print(
    f"  mirror pair (-1.5, +{w0:g}) / (+1.5, -{w0:g}), reflection y -> -y: largest |x - x'|, |y + y'|, "
    f"|theta + theta'| over all steps = {mir:.1e}"
)
print(
    f"  same offset +1.5 w/o the chirality flip: closest {cev[3][1]:.3f} µm vs {cev[2][1]:.3f} µm "
    "-> chirality breaks the up-down symmetry"
)
print()

# %% step refinement on a representative chiral case that enters
br = -1.5
ex = exact(br, w0)
hs = 0.08 / 2.0 ** np.arange(7)
ref = []
for hh in hs:
    t2, x2, y2, th2 = run(br, w0, h=hh)
    ev = events(t2, x2[:, 0], y2[:, 0], th2[:, 0])
    ref.append(
        [
            ev[0] - ex[0],
            ev[1] - ex[1],
            ev[2][0] - ex[2][0],
            np.hypot(ev[2][1] - ex[2][1], ev[2][2] - ex[2][2]),
            ev[2][3] - ex[2][3],
        ]
    )
ref = np.array(ref)
print(
    f"step refinement, b = {br:g} µm, Omega0 = +{w0:g} rad/s, found - analytic; analytic: t in {ex[0]:.6f} s, "
    f"closest {ex[1]:.6f} µm, t exit {ex[2][0]:.6f} s, heading {ex[2][3]:.6f} rad"
)
print(
    f"  {'h (s)':>9}{'steps':>7}{'t in (s)':>11}{'closest (µm)':>14}{'t exit (s)':>12}{'ratio':>7}"
    f"{'exit position (µm)':>20}{'heading (rad)':>15}{'heading (deg)':>15}"
)
for j, hh in enumerate(hs):
    ratio = f"{ref[j - 1, 2] / ref[j, 2]:7.3f}" if j else " " * 7
    print(
        f"  {hh:9g}{round(T / hh):7d}{ref[j, 0]:11.2e}{ref[j, 1]:14.2e}{ref[j, 2]:12.2e}{ratio}"
        f"{ref[j, 3]:20.2e}{ref[j, 4]:15.2e}{np.degrees(ref[j, 4]):15.2e}"
    )
print("  exit position = distance between found + analytic exit points")
print()

# %% matched uniform-field controls on the Week 8 offsets
ws = (0.0, w0, -w0)
ctrl = {}  # (b, Omega0) -> events
paths = {}  # Omega0 -> (x, y) for the figure
grid_gap = 0.0
for w in ws:
    t, x, y, th = run(bs, w)
    paths[w] = x, y
    for p, b in enumerate(bs):
        ctrl[b, w] = events(t, x[:, p], y[:, p], th[:, p])
        grid_gap = max(grid_gap, gap(ctrl[b, w], exact(b, w)))
shift = (
    w0 * (R**2 - a**2) / (2 * v)
)  # closest < a <-> -a - shift < b < a - shift, Omega0 = +w0
enter = {w: [b for b in bs if ctrl[b, w][0] is not None] for w in ws}
# whole -w0 family vs the +w0 family reflected: bs symmetric -> column order reversed
grid_mir = max(
    np.abs(paths[w0][0] - paths[-w0][0][:, ::-1]).max(),
    np.abs(paths[w0][1] + paths[-w0][1][:, ::-1]).max(),
)

print(
    f"matched uniform-field controls for Week 8: {bs.size} offsets b = {bs[0]:g}..{bs[-1]:g} µm in 0.5 µm "
    f"steps, h = {h:g} s, limit {T:g} s"
)
print(
    f"  every entry classification matches the analytic path; largest |found - analytic| = {grid_gap:.1e}"
)
print(
    "  "
    + " " * 7
    + "".join(
        f"{'Omega0 = ' + (format(w, '+g') if w else '0') + ' rad/s':>44}" for w in ws
    )
)
print(
    f"  {'b (µm)':>7}"
    + f"{'in':>6}{'closest (µm)':>13}{'t exit (s)':>11}{'heading (deg)':>14}" * 3
)
for b in bs:
    row = ""
    for w in ws:
        ev = ctrl[b, w]
        row += f"{'y' if ev[0] is not None else '-':>6}{ev[1]:13.3f}" + (
            f"{ev[2][0]:11.3f}{np.degrees(ev[2][3]):14.3f}"
            if ev[2]
            else f"{'none':>11}{'':>14}"
        )
    print(f"  {b:7g}{row}")
for w in ws:
    print(
        f"  Omega0 = {format(w, '+g') if w else '0'}: {len(enter[w])} enter, "
        f"b = {min(enter[w]):g}..{max(enter[w]):g} µm; "
        f"{sum(ctrl[b, w][2] is None for b in bs)} without exit by {T:g} s; "
        f"latest exit {max(ctrl[b, w][2][0] for b in bs):.3f} s"
    )
print(
    f"  analytic window: Omega0 = 0 -> |b| < {a:g}; Omega0 = ±{w0:g} -> shifted by ∓Omega0 (R² - a²)/(2 v) "
    f"= ∓{shift:g} µm:"
)
print(
    f"    {-a - shift:g} < b < {a - shift:g} for +{w0:g}, {shift - a:g} < b < {shift + a:g} for -{w0:g}; "
    f"-{w0:g} family = +{w0:g} family reflected y -> -y, largest |x - x'|, |y + y'| {grid_mir:.1e} µm"
)
print()

# %% why the control has to match: chiral control vs a straight-line reference, same b
dth = np.array([compare(ctrl[b, w0], ctrl[b, 0.0])[0] for b in bs])
want = np.array([exact(b, w0)[2][3] for b in bs])  # Omega0 t exit, all < pi here
flips = [b for b in bs if (ctrl[b, w0][0] is None) != (ctrl[b, 0.0][0] is None)]
zero = [compare(ctrl[b, w0], ctrl[b, w0]) for b in bs]
print(
    f"no field at all, Omega0 = +{w0:g} controls judged against a straight-line reference (same b):"
)
print(
    f"  heading difference at exit {np.degrees(dth.min()):.2f}..{np.degrees(dth.max()):.2f} deg "
    f"(= Omega0 t exit; largest |found - analytic| {np.abs(dth - want).max():.1e} rad)"
)
print(
    f"  entry differs at {len(flips)} of {bs.size} offsets: b = {', '.join(f'{b:g}' for b in flips)} µm"
)
print(
    f"  a control compared w/ itself gives {max(abs(d) for z in zero for d in z):g} (heading + exit time); "
    "Week 8's zero-amplitude field run vs its control must give the same"
)

# time limit: the run stays in the table w/o an exit
t, x, y, th = run(0.0, 0.0, T=8.0)
cut = events(t, x[:, 0], y[:, 0], th[:, 0])
print(
    f"  time limit 8 s, b = 0, Omega0 = 0 (exit due at 10 s): entry {fmt(cut[0])} s, closest {cut[1]:g} µm, "
    f"first exit {'none' if cut[2] is None else cut[2][0]} -> heading difference vs control "
    f"{compare(cut, sev[0])[0]}"
)
print()

# %% checks
# straight + between-point crossings: Euler exact for a constant heading -> rounding only
assert straight_gap < 1e-12 and gap(bev, bex) < 1e-12
assert stored > a and bev[0] is not None, "between-point test not meaningful"
# launch on r = R exactly; rule never exits at t = 0, every straight run exits as predicted
assert max(naive) == 0 and min(ev[2][0] for ev in sev) > 0
# free circles: entry as predicted (in gap); Euler error at h = 0.01 s < 0.05 (s, µm, rad), fixed before the run
assert max(circle_gap) < 0.05 and grid_gap < 0.05
assert mir < 1e-12 and grid_mir < 1e-12, "mirror pair not mirrored"
# first order: halving h halves the exit-time error
assert np.allclose(ref[:-1, 2] / ref[1:, 2], 2, rtol=0, atol=0.1), (
    "exit time error not first order"
)
# controls: windows as derived, every run exits within the limit
assert all((abs(b) < a) == (b in enter[0.0]) for b in bs)
assert all((-a - shift < b < a - shift) == (b in enter[w0]) for b in bs)
assert all((-a + shift < b < a + shift) == (b in enter[-w0]) for b in bs)
assert all(ev[2] is not None for ev in ctrl.values())
assert cut[2] is None and np.isnan(compare(cut, sev[0])[0])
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
blue, gray, ink = "#2a78d6", "#b4b2aa", "#52514e"
ring = np.linspace(0, 2 * np.pi, 400)

fig, axs = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
for ax, w in zip(axs, ws[:2]):
    x, y = paths[w]
    ax.fill(
        a * np.cos(ring),
        a * np.sin(ring),
        fc=blue + "1f",
        ec=blue,
        lw=1.2,
        label=f"Central disk, $r$ < {a:g} µm",
    )
    ax.plot(
        R * np.cos(ring),
        R * np.sin(ring),
        color=ink,
        lw=1.2,
        label=f"Observation boundary, $r$ = {R:g} µm",
    )
    for p, b in enumerate(bs):
        ev = ctrl[b, w]
        k = int(np.ceil(ev[2][0] / h)) + 1  # stored points up to just past the exit
        col = blue if ev[0] is not None else gray
        ax.plot(
            x[:k, p], y[:k, p], color=col, lw=1.1, zorder=2 if ev[0] is not None else 1
        )
        ax.plot(
            ev[2][1], ev[2][2], "o", color=col, ms=4, mec="white", mew=0.6, zorder=3
        )
    ax.plot(x[0], y[0], "|", color=ink, ms=5, label="Launch, heading $+x$")
    ax.plot([], [], color=blue, lw=1.1, label="Path enters disk")
    ax.plot([], [], color=gray, lw=1.1, label="Path does not enter")
    ax.plot(
        [],
        [],
        "o",
        color=gray,
        ms=4,
        mec="white",
        mew=0.6,
        label="First exit (path color)",
    )
    ax.set_aspect("equal")
    ax.set(xlim=(-11.5, 11.5), ylim=(-11.5, 11.5), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
    ax.grid(True, color="#e6e5e0", lw=0.8)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=6,
    frameon=False,
)
axs[0].set_title(
    rf"(a) $\Omega_0$ = 0: straight paths, entry for $|b|$ < {a:g} µm"
    "\n"
    f"Uniform field $v$ = {v:g} µm/s, {bs.size} offsets $b$ = {bs[0]:g} to {bs[-1]:g} µm, "
    "launch heading $+x$"
)
axs[1].set_title(
    rf"(b) $\Omega_0$ = +{w0:g} rad/s: free circles, radius {v / w0:g} µm"
    "\n"
    rf"Entry for {-a - shift:g} < $b$ < {a - shift:g} µm; mirror image for $\Omega_0$ = −{w0:g} rad/s"
)
fig.savefig("figures/radial_setup.png")
print("saved figures/radial_setup.png")
