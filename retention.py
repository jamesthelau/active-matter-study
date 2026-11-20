"""week 11, does inward steering raise entry into the disk, retention after entry, or both?
Back to the symmetric hill of Weeks 8-9, v0(r) = v + A max(1 - r²/L², 0)³ with v = A = 2 µm/s,
L = 6 µm, W = 1 µm and Omega0 = 0. Three conditions share every launch and, once noise is on,
every increment: the uniform control (A = 0), the hill with straight wiring (Cw = +1) and the
hill with crossed wiring (Cw = -1). Crossing the wiring swaps which actuator receives which
reading. The readings, their mean and so the translation stay the same; only the sign of the
field turning changes, and crossed wiring turns the vehicle toward the faster center.

Two clocks, both read on the polygonal Euler path with crossings solved inside each step:
  (a) entry: from launch on r0 = 9 µm to the first entry of the center into r < a = 2 µm. A miss
      is a first outward crossing of R = 10 µm before that; a timeout is neither by T = 30 s.
  (b) escape: from that entry to the first later outward crossing of r = L. Every entrant gets
      20 s from its own entry; one still inside then is censored at 20 s. Leaving r < a on the
      way out does not stop this clock.

Noise off first, where a straight uniform path takes [sqrt(L² - b²) + sqrt(a² - b²)]/v from
entry to escape (4 s at b = 0). Then D_R = 0.04 1/s with D_T = W² D_R/4.

Units µm, s, rad. The hill, its amplitude and the noise level are illustrative, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% parameters
v = 2.0  # µm/s
A = 2.0  # µm/s, hill amplitude
L = 6.0  # µm, hill radius and escape boundary
W = 1.0  # µm
a = 2.0  # µm, entry disk
R = 10.0  # µm, exit circle of the entry clock
r0 = 9.0  # µm, launch circle; nodes start at r >= 8.5, outside the hill
h = 0.01  # s
T = 30.0  # s, entry clock limit
follow = 20.0  # s of escape clock per entrant
bs = np.arange(-7.75, 8, 0.5)  # µm, the 32 offsets of Weeks 7-10
DR = 0.04  # 1/s
conds = (
    ("uniform", 0.0, 1),
    ("straight", A, 1),
    ("crossed", A, -1),
)  # name, amplitude, Cw
marks = (5.0, 10.0, 20.0)  # s after entry

# set before the first noisy run. 2000 replicates of the 32 offsets puts the SE of an entry fraction
# under sqrt(0.25/32/2000) = 0.0025, and gives each condition thousands of entrants to time
K = 2000
seed = 2030
K_ref = 250  # replicates in the noisy refinement


def speed(x, y, amp):
    return v + amp * np.maximum(1 - (x**2 + y**2) / L**2, 0) ** 3


def clocks(b, DR=0.0, rng=None, h=h, m=1, follow=follow, keep=None):
    """Euler-Maruyama for the three conditions (rows) and many launches (columns) at once.

    Every row of a column receives the same increments. Each increment is a sum of m standard
    normals over sqrt(m), so h with m = 4 follows the Brownian path that h/4 draws with m = 1.
    Returns arrays [row, launch]: state (0 entered, 1 missed, 2 timed out), t_in, tau (escape
    time after entry; nan if censored or never entered). keep = launch indices whose paths are
    stored as path[step, x/y, row, kept launch]."""
    b = np.asarray(b, float)
    k, n = len(conds), b.size
    amp = np.array([[c[1]] for c in conds])
    cw = np.array([[c[2]] for c in conds])
    n_entry, steps = round(T / h), round((T + follow) / h)
    assert abs(n_entry * h - T) < 1e-9 and abs(steps * h - T - follow) < 1e-9, (
        "T or follow is not whole steps"
    )
    sT, sR = np.sqrt(2 * (W**2 * DR / 4) * h), np.sqrt(2 * DR * h)
    x = np.tile(-np.sqrt(r0**2 - b**2), (k, 1))
    y = np.tile(b, (k, 1))
    th = np.zeros((k, n))
    state = np.full((k, n), -1)  # -1 while the entry clock runs
    inside = np.zeros((k, n), bool)  # escape clock running
    t_in, tau = np.full((k, n), np.nan), np.full((k, n), np.nan)
    track = None if keep is None else [np.stack([x[:, keep], y[:, keep]])]
    for i in range(steps):
        t0 = h * i
        xi = (
            np.zeros((3, n))
            if rng is None
            else rng.standard_normal((m, 3, n)).sum(axis=0) / np.sqrt(m)
        )
        c, s = np.cos(th), np.sin(th)
        vL = speed(
            x - W / 2 * s, y + W / 2 * c, amp
        )  # left node r + (W/2) n, n = (-sin, cos)
        vR = speed(x + W / 2 * s, y - W / 2 * c, amp)
        turn = cw * (vR - vL) / W
        xn = x + h * (vL + vR) / 2 * c + sT * xi[0]
        yn = y + h * (vL + vR) / 2 * s + sT * xi[1]
        thn = th + h * turn + sR * xi[2]

        # each crossing is a root of |p + f d| = r on this straight step
        dx, dy = xn - x, yn - y
        d2 = dx**2 + dy**2
        B = x * dx + y * dy
        p2 = x**2 + y**2

        # escape: the larger root for r = L. Only paths that entered on an earlier step are tested,
        # since one step would have to be 4 µm long to enter and escape together
        disc = B**2 - d2 * (p2 - L**2)
        f = (-B + np.sqrt(np.maximum(disc, 0))) / d2
        te = t0 + f * h - t_in
        esc = inside & (disc > 0) & (f > 0) & (f <= 1) & (te <= follow)
        tau[esc] = te[esc]
        inside &= ~(
            esc | (t0 + h - t_in >= follow)
        )  # a window that closes in this step without escape is censored

        # entry before the first outward crossing of R, closest point cut at that crossing (Weeks 7-9)
        pre = state < 0
        disc = B**2 - d2 * (p2 - R**2)
        f = (-B + np.sqrt(np.maximum(disc, 0))) / d2
        out = pre & (disc > 0) & (f > 0) & (f <= 1)
        sc = np.clip(-B / d2, 0, np.where(out, f, 1))
        new = pre & (np.hypot(x + sc * dx, y + sc * dy) < a)
        s1 = (
            -B - np.sqrt(np.maximum(B**2 - d2 * (p2 - a**2), 0))
        ) / d2  # smaller root for r = a
        t_in[new] = (t0 + np.maximum(s1, 0) * h)[new]
        state[new] = 0
        state[out & ~new] = 1
        inside |= new
        if i == n_entry - 1:
            state[state < 0] = 2

        x, y, th = xn, yn, thn
        if keep is not None:
            track.append(np.stack([x[:, keep], y[:, keep]]))
        if not (inside.any() or (state < 0).any()):
            break
    assert not inside.any() and (state >= 0).all(), (
        "a clock was still running at the end"
    )
    res = {"state": state, "t_in": t_in, "tau": tau, "follow": follow}
    if keep is not None:
        res["path"] = np.array(track)
    return res


def escape(r, j):
    """entrants of row j: tau capped at that run's follow-up (censored = follow-up) and the censored mask"""
    e = r["state"][j] == 0
    cens = e & np.isnan(r["tau"][j])
    return np.where(cens, r["follow"], r["tau"][j])[e], cens[e]


def mse(q):
    return q.mean(), q.std(ddof=1) / np.sqrt(q.size)


names = [c[0] for c in conds]
print(
    "does crossed (inward-steering) wiring raise disk entry, retention after entry, or both?"
)
print(
    f"  v0(r) = {v:g} + A max(1 - r²/L², 0)³ µm/s, L = {L:g} µm; conditions: uniform (A = 0), hill A = {A:g} µm/s "
    "with straight (Cw = +1) and crossed (Cw = -1) wiring"
)
print(
    f"  W = {W:g} µm, Omega0 = 0; launch on r0 = {r0:g} µm at (-sqrt(r0² - b²), b), heading +x; {bs.size} offsets "
    f"b = {bs[0]:g}..{bs[-1]:g} µm; h = {h:g} s"
)
print(
    f"  entry clock: first entry into r < {a:g} µm before the first outward crossing of R = {R:g} µm (miss) "
    f"or {T:g} s (timeout)"
)
print(
    f"  escape clock: from entry to the first later outward crossing of r = {L:g} µm; {follow:g} s per entrant, "
    "then censored"
)
print()

# %% which way does each wiring turn the familiar state? (prediction on file before the first run:
# straight counterclockwise, away from the center; crossed clockwise, toward it)
vL0, vR0 = speed(0.0, 2.0, A), speed(0.0, 1.0, A)
print(
    "turning at Module 1's state, center (0, 1.5) µm, heading 0: left node (0, 2), right node (0, 1)"
)
print(
    f"  readings vL = {vL0:.4f}, vR = {vR0:.4f} µm/s and mean {(vL0 + vR0) / 2:.4f} µm/s under either wiring"
)
print(
    f"  straight: dθ/dt = {(vR0 - vL0) / W:+.4f} rad/s, counterclockwise, away from the center; "
    f"crossed: {-(vR0 - vL0) / W:+.4f} rad/s, clockwise, toward it"
)
assert vR0 > vL0

# ray limit, W -> 0: curvature = -Cw n.grad(ln v0), so paths behave as rays with index v0^(-Cw), and
# n r sin(psi) is conserved. r v0(r) rising everywhere means one turning point per path, no circular orbit
rr = np.linspace(1e-6, L, 600_001)
rise = np.gradient(rr * speed(rr, 0.0, A), rr)
print(
    f"  ray limit (W -> 0): d(r v0)/dr >= {rise.min():.3f} µm/s on 0 < r < L, so no circular orbit; entry for "
    f"|b| < {a * speed(a, 0, A) / v:.3f} (crossed), {a:g} (uniform), {a * v / speed(a, 0, A):.3f} µm (straight)"
)
print()

# %% noise off: who enters, and how long do they stay?
off = clocks(bs, keep=np.arange(bs.size))
print(
    "noise off, every launch; t_in = entry time from launch, tau = escape time from entry (s)"
)
print(f"  {'b (µm)':>7}" + "".join(f"{n:>22}" for n in names))
print(f"  {'':>7}" + f"{'t_in':>12}{'tau':>10}" * 3)
for p in np.flatnonzero(bs > 0):
    row = f"  {bs[p]:7g}"
    for j in range(3):
        st = off["state"][j, p]
        row += (
            f"{off['t_in'][j, p]:12.4f}{off['tau'][j, p]:10.4f}"
            if st == 0
            else f"{('miss', '', 'timeout')[st - 1]:>22}"
        )
    print(row)
mir = np.argsort(-bs)  # b to -b
assert (off["state"][:, mir] == off["state"]).all()
g_mir = max(np.nanmax(np.abs(off[key][:, mir] - off[key])) for key in ("t_in", "tau"))
print(
    f"  b < 0 mirrors b > 0 (same states; largest |difference| in t_in, tau = {g_mir:.1e} s)"
)
assert g_mir < 1e-12
for j, n in enumerate(names):
    e = off["state"][j] == 0
    tq = off["tau"][j][e]
    print(
        f"  {n:<9}: {e.sum():2d}/{bs.size} enter (b = {bs[e].min():g}..{bs[e].max():g}), {(off['state'][j] == 1).sum()} miss, "
        f"{(off['state'][j] == 2).sum()} time out; tau {tq.min():.3f}..{tq.max():.3f} s, mean {tq.mean():.3f} s; "
        f"still inside at {', '.join(f'{t:g}' for t in marks)} s: {', '.join(str((tq > t).sum()) for t in marks)}"
    )
print()

# %% does the clock read the chord formula, and exactly 4 s at b = 0?
ue = np.abs(bs) < a
t_exact = (np.sqrt(r0**2 - bs[ue] ** 2) - np.sqrt(a**2 - bs[ue] ** 2)) / v
tau_exact = (np.sqrt(L**2 - bs[ue] ** 2) + np.sqrt(a**2 - bs[ue] ** 2)) / v
g_in = np.abs(off["t_in"][0][ue] - t_exact).max()
g_tau = np.abs(off["tau"][0][ue] - tau_exact).max()
zero = clocks([0.0])
print("check 1, clocks against the straight uniform path, noise off")
print(
    f"  |b| < {a:g}: largest |t_in - exact| = {g_in:.1e} s, |tau - exact| = {g_tau:.1e} s over {ue.sum()} entrants; "
    f"the rest miss: {(off['state'][0][~ue] == 1).all()}"
)
print(
    f"  b = 0 (extra launch): t_in = {zero['t_in'][0, 0]:.12f} s, tau = {zero['tau'][0, 0]:.12f} s (exact 3.5, 4)"
)
assert g_in < 1e-9 and g_tau < 1e-9 and (off["state"][0][~ue] == 1).all()
assert abs(zero["tau"][0, 0] - 4) < 1e-9
# a 3.5 s window closes mid-step: entrants with exact tau > 3.5 must be censored, the rest unchanged
short = clocks(bs, follow=3.5)
cut = np.isnan(short["tau"][0][ue])
print(
    f"  with a 3.5 s window instead of {follow:g} s: censored at b = {', '.join(f'{b:g}' for b in bs[ue][cut])} "
    f"(exact tau > 3.5 there); others keep tau to {np.abs(short['tau'][0][ue][~cut] - tau_exact[~cut]).max():.1e} s"
)
assert (cut == (tau_exact > 3.5)).all() and np.abs(
    short["tau"][0][ue][~cut] - tau_exact[~cut]
).max() < 1e-9
# ...and through the summary: each censored entrant counts 3.5 s in mean min(tau, 3.5 s), not 20
tq, cens = escape(short, 0)
rmst = np.minimum(tau_exact, 3.5).mean()
print(
    f"  summary of that run: {cens.sum()} censored entrants, each counted as {tq[cens][0]:g} s; "
    f"mean min(tau, 3.5 s) = {tq.mean():.6f} s, exact {rmst:.6f} s"
)
assert cens.sum() == 6 and (tq[cens] == 3.5).all() and abs(tq.mean() - rmst) < 1e-9

# step refinement, noise off: same entrants, tau changing at first order
print("  step refinement, noise off, every launch and condition:")
print(
    f"  {'h (s)':>9}"
    + "".join(f"{'entrants ' + n:>20}" for n in names)
    + f"{'max |tau - tau(h/4)| (s)':>27}"
)
ref = {hh: clocks(bs, h=hh) for hh in (h, h / 2, h / 4)}
for hh, r in ref.items():
    assert (r["state"] == off["state"]).all(), "an entry changed with h"
    print(
        f"  {hh:9g}"
        + "".join(f"{(r['state'][j] == 0).sum():>20d}" for j in range(3))
        + f"{np.nanmax(np.abs(r['tau'] - ref[h / 4]['tau'])):27.5f}"
    )
d1, d2 = (
    np.nanmax(np.abs(ref[p]["tau"] - ref[q]["tau"]))
    for p, q in ((h, h / 2), (h / 2, h / 4))
)
print(
    f"  largest tau change h to h/2 over h/2 to h/4: {d1 / d2:.2f} (2 for first order); no entry changes (asserted)"
)
print()

# %% with noise: paired runs from one seed
root = np.random.SeedSequence(seed)
main_seq, ref_seq = root.spawn(2)
N = K * bs.size
run = clocks(np.tile(bs, K), DR, np.random.default_rng(main_seq))
print(
    f"with noise: D_R = {DR:g} 1/s, D_T = W² D_R/4 = {W**2 * DR / 4:g} µm²/s; {K} replicates x {bs.size} offsets = {N} "
    f"launches, the same increments for all three conditions; SeedSequence({seed})"
)
print()

print("entry clock, fractions of all launches; ± is 1 SE over replicates")
print(
    f"  {'':<10}{'entered':>18}{'missed':>18}{'timed out':>12}{'latest entry (s)':>18}"
)
for j, n in enumerate(names):
    st = run["state"][j]
    row = f"  {n:<10}"
    for code in (0, 1):
        mu, se = mse((st == code).reshape(K, -1).mean(1))
        row += f"{mu:10.4f} ± {se:.4f}"
    print(row + f"{(st == 2).sum():8d}/{N}{np.nanmax(run['t_in'][j]):14.2f}")
ent = run["state"] == 0
print("  paired differences in P(enter), and launches gained / lost:")
for p, q in ((2, 0), (1, 0), (2, 1)):
    mu, se = mse((ent[p].astype(float) - ent[q]).reshape(K, -1).mean(1))
    print(
        f"    {names[p]} - {names[q]}: {mu:+.4f} ± {se:.4f}; enter only under {names[p]} {(ent[p] & ~ent[q]).sum()}, "
        f"only under {names[q]} {(ent[q] & ~ent[p]).sum()}"
    )
print()

print(
    f"escape clock, entrants only; S(t) = fraction not yet escaped through r = {L:g} µm at t after entry"
)
print("  ± is 1 SE treating entrants as independent launches; counts in brackets")
print(
    f"  {'':<10}{'entrants':>9}"
    + "".join(f"{'S(' + format(t, 'g') + ' s)':>22}" for t in marks)
    + f"{'mean min(tau, 20 s)':>23}{'median tau':>12}{'max escaped':>13}"
)
for j, n in enumerate(names):
    tq, cens = escape(run, j)
    row = f"  {n:<10}{tq.size:9d}"
    for t in marks:
        S = (tq > t).mean() if t < follow else cens.mean()
        row += f"{S:9.4f} ± {np.sqrt(S * (1 - S) / tq.size):.4f} ({(tq > t).sum() if t < follow else cens.sum():>3})"
    mu, se = mse(tq)
    print(row + f"{mu:15.3f} ± {se:.3f}{np.median(tq):12.3f}{tq[~cens].max():13.2f}")
print(
    f"  cutoffs: still inside at {follow:g} s after entry, each observed {follow:g} s from its own entry: "
    + ", ".join(f"{n} {escape(run, j)[1].sum()}" for j, n in enumerate(names))
    + f"; timed out before entry, observed {T:g} s from launch: "
    + ", ".join(f"{n} {(run['state'][j] == 2).sum()}" for j, n in enumerate(names))
)
print(
    "  every entrant, the latest included, was followed until escape or the end of its window (asserted)"
)
print()

print(
    "same launches entering under both conditions: paired difference in min(tau, 20 s); ± is 1 SE"
)
for p, q in ((2, 0), (1, 0), (2, 1)):
    both = ent[p] & ent[q]
    tp = np.where(np.isnan(run["tau"][p]), follow, run["tau"][p])[both]
    tq = np.where(np.isnan(run["tau"][q]), follow, run["tau"][q])[both]
    mu, se = mse(tp - tq)
    print(
        f"  {names[p]} - {names[q]}: {both.sum()} launches; means {tp.mean():.3f}, "
        f"{tq.mean():.3f} s; difference {mu:+.3f} ± {se:.3f} s; {names[p]} longer for {(tp > tq).mean():.3f} of them"
    )
print()

# per offset: which launches enter, and how long the entrants stay
pe = ent.reshape(3, K, -1).mean(1)
cnt = ent.reshape(3, K, -1).sum(1)
capped = np.where(np.isnan(run["tau"]), follow, run["tau"])
rm = np.where(ent, capped, 0).reshape(3, K, -1).sum(1) / np.maximum(cnt, 1)
print(
    f"per offset: P(enter) from {K} launches each, and mean min(tau, 20 s) over that offset's entrants "
    "(blank under 20 entrants)"
)
print(
    f"  {'b (µm)':>7}"
    + "".join(f"{'P ' + n:>14}" for n in names)
    + "".join(f"{'tau ' + n:>16}" for n in names)
)
for p, b in enumerate(bs):
    print(
        f"  {b:7g}"
        + "".join(f"{pe[j, p]:14.4f}" for j in range(3))
        + "".join(
            f"{rm[j, p]:16.3f}" if cnt[j, p] >= 20 else f"{'':>16}" for j in range(3)
        )
    )
print()

# %% what does a long crossed stay look like? replay the main stream, keeping only the 8 longest
longest = np.argsort(np.where(ent[2], -capped[2], np.inf))[:8]
rep = clocks(np.tile(bs, K), DR, np.random.default_rng(main_seq), keep=longest)
assert all(
    np.array_equal(rep[key], run[key], equal_nan=True)
    for key in ("state", "t_in", "tau")
), "replay differs"
print(
    f"the {longest.size} longest crossed-wiring stays (main stream replayed with identical outcomes); net turns = "
    "change in polar angle about the center while the escape clock runs, over 2 pi"
)
for k, p in enumerate(longest):
    i0, i1 = (
        int(run["t_in"][2, p] / h),
        int(np.ceil((run["t_in"][2, p] + capped[2, p]) / h)) + 1,
    )
    xx, yy = rep["path"][i0:i1, 0, 2, k], rep["path"][i0:i1, 1, 2, k]
    ang = np.unwrap(np.arctan2(yy, xx))
    print(
        f"  b = {np.tile(bs, K)[p]:+5.2f} µm, entry at {run['t_in'][2, p]:5.2f} s, tau = {capped[2, p]:5.2f} s, "
        f"net turns {abs(ang[-1] - ang[0]) / (2 * np.pi):.2f}, closest approach {np.hypot(xx, yy).min():.2f} µm"
    )
print()

# %% does the noisy outcome hold at h/2 and h/4 on the same Brownian paths?
print(
    f"check 2, step refinement with noise: {K_ref} replicates x {bs.size} offsets; h and h/2 use sums of 4 and 2 "
    "increments drawn at h/4"
)
print(
    f"  {'h (s)':>9}{'cond':>10}{'P(enter)':>10}{'flips vs h/4':>14}{'entrants':>10}{'S(5 s)':>9}"
    f"{'mean min(tau, 20)':>19}{'change vs h/4, same launches':>30}"
)
refn = {}
for hh, mm in ((h, 4), (h / 2, 2), (h / 4, 1)):
    refn[hh] = clocks(
        np.tile(bs, K_ref), DR, np.random.default_rng(ref_seq), h=hh, m=mm
    )
fine_r = refn[h / 4]
for hh, r in refn.items():
    for j, n in enumerate(names):
        e, ef = r["state"][j] == 0, fine_r["state"][j] == 0
        tq, _ = escape(r, j)
        both = e & ef
        dt = (
            np.where(np.isnan(r["tau"][j]), follow, r["tau"][j])
            - np.where(np.isnan(fine_r["tau"][j]), follow, fine_r["tau"][j])
        )[both]
        mu, se = mse(dt) if hh != h / 4 else (0.0, 0.0)
        print(
            f"  {hh:9g}{n:>10}{e.mean():10.4f}{(r['state'][j] != fine_r['state'][j]).sum():>10d}/{e.size}"
            f"{e.sum():8d}{(tq > 5).mean():9.4f}{tq.mean():19.3f}{mu:+21.4f} ± {se:.4f}"
        )
print(
    "  main-run SEs for comparison, P(enter) / mean min(tau, 20): "
    + ", ".join(
        f"{n} {mse(ent[j].reshape(K, -1).mean(1))[1]:.4f} / {mse(escape(run, j)[0])[1]:.3f}"
        for j, n in enumerate(names)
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
gray, ink, grid, light = "#9c9a92", "#52514e", "#e6e5e0", "#6aabf1"
col = {
    0: "#52514e",
    1: "#257de0",
    2: "#f47230",
}  # ink, then categorical slots 1-2 (validated in Week 9)
mk = {0: "o", 1: "s", 2: "^"}
label = {
    0: "Uniform control ($A$ = 0)",
    1: "Hill, straight wiring ($C_w$ = +1)",
    2: "Hill, crossed wiring ($C_w$ = −1)",
}
ring = np.linspace(0, 2 * np.pi, 400)
fig = plt.figure(figsize=(13, 16), layout="constrained")
gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 0.85, 0.95])

# (a)-(c): noise-off paths, entrants in color, misses in gray, each drawn until it leaves r = R
for j in range(3):
    ax = fig.add_subplot(gs[0, 2 * j : 2 * j + 2])
    ax.fill(L * np.cos(ring), L * np.sin(ring), fc=light + "26", ec=light, lw=0.8)
    ax.fill(a * np.cos(ring), a * np.sin(ring), fc=ink + "1f", ec=ink, lw=1.0)
    ax.plot(R * np.cos(ring), R * np.sin(ring), color=ink, lw=1.0)
    path = off["path"]
    for p in range(bs.size):
        px, py = path[:, 0, j, p], path[:, 1, j, p]
        k = np.flatnonzero(np.hypot(px, py) > R)
        k = k[0] + 1 if k.size else px.size
        e = off["state"][j, p] == 0
        ax.plot(
            px[:k],
            py[:k],
            color=col[j] if e else gray,
            lw=1.3 if e else 0.7,
            alpha=1 if e else 0.7,
            zorder=3 if e else 2,
        )
    e = off["state"][j] == 0
    ax.set_aspect("equal")
    ax.set(xlim=(-10.5, 10.5), ylim=(-10.5, 10.5), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
    ax.set_title(
        f"({'abc'[j]}) {label[j]}\nNoise off: {e.sum()}/{bs.size} enter, $|b|$ ≤ {np.abs(bs[e]).max():g} µm; "
        f"$\\tau$ = {off['tau'][j][e].min():.2f}–{off['tau'][j][e].max():.2f} s",
        fontsize=9.5,
    )

# (d) entry probability by offset
ax = fig.add_subplot(gs[1, :3])
for j in range(3):
    ax.errorbar(
        bs,
        pe[j],
        yerr=1.96 * np.sqrt(pe[j] * (1 - pe[j]) / K),
        fmt=mk[j] + "-",
        color=col[j],
        ms=4.5,
        lw=1,
        elinewidth=0.8,
        capsize=0,
        label=f"{label[j]}, $D_R$ = {DR:g} s$^{{-1}}$",
    )
    ax.step(
        bs,
        (off["state"][j] == 0).astype(float),
        where="mid",
        color=col[j],
        lw=0.8,
        ls=(0, (2, 2)),
        alpha=0.7,
    )
ax.plot(
    [],
    [],
    color=ink,
    lw=0.9,
    ls=(0, (2, 2)),
    label="Noise off (each condition's color)",
)
ax.set(
    xlabel="Launch offset $b$ (µm)",
    ylabel=f"P(center enters $r$ < {a:g} µm)",
    ylim=(-0.03, 1.05),
)
ax.grid(True, color=grid, lw=0.8)
ax.set_title(
    f"(d) Entry clock: which launches enter, before the first exit through $r$ = {R:g} µm or {T:g} s\n"
    f"Fraction of all launches: "
    + ", ".join(f"{n} {ent[j].mean():.3f}" for j, n in enumerate(names))
)
ax.legend(loc="upper right", fontsize=8, framealpha=0.95)

# (e) escape time by offset, entrants only
ax = fig.add_subplot(gs[1, 3:])
bu = np.linspace(-a + 1e-9, a - 1e-9, 400)
ax.plot(
    bu,
    (np.sqrt(L**2 - bu**2) + np.sqrt(a**2 - bu**2)) / v,
    color=ink,
    lw=0.9,
    ls=(0, (3, 3)),
    label="Uniform, straight path (exact)",
)
for j in range(3):
    ok = cnt[j] >= 20
    se = np.array(
        [
            mse(
                np.where(np.isnan(run["tau"][j]), follow, run["tau"][j])[
                    (np.tile(bs, K) == b) & ent[j]
                ]
            )[1]
            if ok[p]
            else 0
            for p, b in enumerate(bs)
        ]
    )
    ax.errorbar(
        bs[ok],
        rm[j][ok],
        yerr=1.96 * se[ok],
        fmt=mk[j],
        color=col[j],
        ms=5,
        capsize=0,
        lw=0.8,
        label=f"{label[j]}, noisy",
    )
    e = off["state"][j] == 0
    ax.plot(
        bs[e], off["tau"][j][e], mk[j], mfc="white", mec=col[j], mew=1.1, ms=8, zorder=1
    )
ax.plot([], [], "o", mfc="white", mec=ink, ms=8, label="Noise off (open markers)")
ax.set(
    xlabel="Launch offset $b$ (µm)",
    ylabel="Mean min($\\tau$, 20 s) over entrants (s)",
    xlim=(-8.2, 8.2),
    ylim=(2.35, 4.75),
)
ax.grid(True, color=grid, lw=0.8)
ax.set_title(
    f"(e) Escape clock: time from entry to the first exit through $r$ = {L:g} µm\n"
    "Offsets with at least 20 entrants; 95% intervals"
)
ax.legend(loc="upper center", fontsize=8, ncol=2, framealpha=0.95)

# (f) survival after entry
ax = fig.add_subplot(gs[2, :2])
for j in range(3):
    tq, cens = escape(run, j)
    ts = np.sort(
        tq[~cens]
    )  # censored entrants never step down -> curve ends at their fraction
    S = 1 - np.arange(1, ts.size + 1) / tq.size
    ax.step(
        np.r_[0, ts, run["follow"]],
        np.r_[1, S, cens.mean()],
        where="post",
        color=col[j],
        lw=1.4,
        label=f"{names[j].capitalize()}, {tq.size} entrants",
    )
    to, cens = escape(off, j)
    S = 1 - np.arange(1, (~cens).sum() + 1) / to.size
    ax.step(
        np.r_[0, np.sort(to[~cens]), off["follow"]],
        np.r_[1, S, cens.mean()],
        where="post",
        color=col[j],
        lw=0.9,
        ls=(0, (2, 2)),
    )
for t in marks:
    ax.axvline(t, color=ink, lw=0.7, ls=(0, (1, 2)))
ax.plot([], [], color=ink, lw=0.9, ls=(0, (2, 2)), label="Noise off")
ax.set_yscale("log")
ax.set(
    xlabel="Time since entry (s)",
    ylabel=f"Fraction not yet escaped through $r$ = {L:g} µm",
    xlim=(0, 20.5),
    ylim=(1 / (2 * ent.sum(1).max()), 1.5),
)
ax.grid(True, color=grid, lw=0.8)
ax.set_title(
    f"(f) Retention after entry, $D_R$ = {DR:g} s$^{{-1}}$\nDotted vertical lines at 5, 10, 20 s"
)
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

# (g) entry against retention, one point per condition
ax = fig.add_subplot(gs[2, 2:4])
for j in range(3):
    tq, _ = escape(run, j)
    pm, ps = mse(ent[j].reshape(K, -1).mean(1))
    tm, ts = mse(tq)
    ax.errorbar(
        pm,
        tm,
        xerr=1.96 * ps,
        yerr=1.96 * ts,
        fmt=mk[j],
        color=col[j],
        ms=9,
        capsize=3,
        label=f"{label[j]}, noisy",
    )
    e = off["state"][j] == 0
    ax.plot(
        e.mean(),
        off["tau"][j][e].mean(),
        mk[j],
        mfc="white",
        mec=col[j],
        mew=1.3,
        ms=11,
    )
ax.plot(
    [],
    [],
    "o",
    mfc="white",
    mec=ink,
    ms=10,
    label="Noise off (fraction of the 32 offsets)",
)
ax.set(
    xlabel="Fraction of launches that enter",
    ylabel="Mean min($\\tau$, 20 s) over entrants (s)",
    xlim=(0.05, 0.5),
    ylim=(2.4, 3.95),
)
ax.grid(True, color=grid, lw=0.8)
ax.set_title(
    "(g) Entry against retention after entry\n95% intervals, smaller than the noisy markers"
)
ax.legend(loc="center", fontsize=7, framealpha=0.95)

# (h) the longest crossed stays: thin from launch to entry, thick while the escape clock runs
ax = fig.add_subplot(gs[2, 4:])
ax.fill(L * np.cos(ring), L * np.sin(ring), fc=light + "26", ec=light, lw=0.8)
ax.fill(a * np.cos(ring), a * np.sin(ring), fc=ink + "1f", ec=ink, lw=1.0)
ax.plot(R * np.cos(ring), R * np.sin(ring), color=ink, lw=1.0)
for k, p in enumerate(longest):
    i0, i1 = (
        int(run["t_in"][2, p] / h),
        int(np.ceil((run["t_in"][2, p] + capped[2, p]) / h)) + 1,
    )
    ax.plot(
        rep["path"][: i0 + 1, 0, 2, k],
        rep["path"][: i0 + 1, 1, 2, k],
        color=gray,
        lw=0.7,
    )
    ax.plot(
        rep["path"][i0:i1, 0, 2, k], rep["path"][i0:i1, 1, 2, k], color=col[2], lw=1.1
    )
    ax.plot(*rep["path"][i1 - 1, :, 2, k], "o", color=col[2], ms=3.5)
ax.plot([], [], color=gray, lw=0.7, label="Launch to entry")
ax.plot([], [], color=col[2], lw=1.1, label="Entry to escape (dot)")
ax.set_aspect("equal")
ax.set(xlim=(-10.5, 10.5), ylim=(-10.5, 10.5), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
ax.set_title(
    f"(h) The {longest.size} longest crossed-wiring stays\n$\\tau$ = "
    f"{capped[2, longest].min():.1f}–{capped[2, longest].max():.1f} s, $D_R$ = {DR:g} s$^{{-1}}$"
)
ax.legend(loc="lower left", fontsize=7, framealpha=0.95)

fig.suptitle(
    rf"Radial hill $v_0(r)$ = {v:g} + {A:g}$\,\max(1-r^2/L^2,0)^3$ µm/s, $L$ = {L:g} µm, straight vs crossed "
    rf"wiring against a uniform control; launch $r$ = {r0:g} µm, $\Omega_0$ = 0",
    fontsize=11,
)
fig.savefig("figures/retention.png")
print("saved figures/retention.png")
