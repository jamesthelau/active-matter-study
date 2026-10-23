"""Week 9: the Week 8 radial hill against its matched uniform field, with noise added
Does the A = 2 µm/s hill still lower the chance that the center enters the disk r < a
once the particles are noisy, and how does chirality change the answer?
v0(r) = v + A max(1 - (r/rf)², 0)³ µm/s against A = 0; straight wiring, W = 1 µm,
    Omega0 = 0, ±0.1 rad/s; field read at each node's actual position, old-state
    Euler–Maruyama, D_T = W² D_R / 4, D_R = 0, 0.04, 0.4 1/s
Launch    radius r0 = 9 µm, at (-sqrt(r0² - b²), b) facing +x, the 32 Week 8 offsets. Week 8 launched
on the exit circle r = R and relied on an inward first step, which noise does not guarantee
Pairing   every hill run shares its launch and all its Brownian increments with a uniform control
Result    change in P(enter before first exit or T), each offset weighted 1/32, SE from independent
          replicates; both directions of change; exit summaries over pairs in which both runs exit
Checks    noise off against Week 8's solver + event code, at r0 and at Week 8's launch r = R;
          A = 0 under identical noise; mirror (b, Omega0) to (-b, -Omega0), pathwise and
          statistical; event resolution with h halved twice, coarser runs driven by summed increments

Units µm, s, rad. Field, amplitude, noise levels and launch radius are illustrative, not measured.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

# %% parameters
v = 2.0  # µm/s, background speed
W = 1.0  # µm
Cw = 1  # straight wiring
a = 2.0  # µm, measurement disk
R = 10.0  # µm, exit circle
r0 = 9.0  # µm, launch radius; both nodes start at r >= 8.5 µm, outside the hill
rf = 6.0  # µm, hill edge
A = 2.0  # µm/s, Week 8's strongest hill
w0 = 0.1  # rad/s
h = 0.01  # s
T = 30.0  # s
bs = np.arange(-7.75, 8, 0.5)  # µm, the 32 Week 7/8 offsets
ws = (0.0, w0, -w0)
DRs = (
    0.0,
    0.04,
    0.4,
)  # 1/s; orientation memory 1/D_R = 25 s and 2.5 s against a ~10 s crossing

# Ensemble size and seed, both fixed before any outcome was seen. One replicate = every offset once.
# A replicate's offset mean of (hill entered - control entered) lies in [-1, 1] with variance at most
# 1/32, so the SE of the primary result cannot exceed sqrt(1/32/K) = 0.004
K = 2000
seed = 2029
K_check = 50  # replicates in the A = 0 check
K_mirror = 100  # replicates in the pathwise mirror check
K_ref = 250  # replicates in each refinement case


def uniform(x, y):
    return np.full_like(x, v)


def hill(A):
    """radial field of amplitude A (µm/s) as a function of node position"""

    def field(x, y):
        return v + A * np.maximum(1 - (x**2 + y**2) / rf**2, 0) ** 3

    return field


# Week 8's deterministic solver and event code (radial_field.py), kept as the noise-off reference.
# events is verbatim; run gains one keyword, the launch radius r_launch (Week 8 launched at R)
def run(b, w, h=h, T=T, field=uniform, r_launch=r0):
    """forward Euler, all launches at once; b, w = offset + Omega0 per launch.
    x, y, theta [i, p] of launch p at t[i]"""
    b = np.atleast_1d(np.asarray(b, float))
    w = np.broadcast_to(w, b.shape)
    assert np.all(np.abs(b) < r_launch), "launch needs |b| < r_launch"
    steps = round(T / h)
    assert abs(steps * h - T) < 1e-9, f"{T} s is not a whole number of {h} s steps"
    t = h * np.arange(steps + 1)
    x = np.zeros((steps + 1, b.size))
    y = np.zeros_like(x)
    th = np.zeros_like(x)
    x[0], y[0] = -np.sqrt(r_launch**2 - b**2), b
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


def simulate(
    b, w, DR, fields, rng=None, h=h, T=T, m=1, flip=False, r_launch=r0, keep=False
):
    """Euler–Maruyama for many launches at once, with events found while stepping.

    Rows are fields and columns are launches; all rows of a column receive the same increments.
    Each increment is a sum of m standard normals divided by sqrt(m), so replaying one seed at
    h with m = 2 follows the same Brownian path as h/2 with m = 1. flip negates the y and angle
    increments (mirror check); rng None means noise off. Returns arrays [row, launch]: enter,
    closest, and t, x, y, theta, Phi at the first exit (nan if none), where Phi is the field's
    own turning, the sum of h Cw (vR - vL)/W along the path up to that exit."""
    b = np.asarray(b, float)
    assert np.all(np.abs(b) < r_launch), "launch needs |b| < r_launch"
    k, n = len(fields), b.size
    steps = round(T / h)
    assert abs(steps * h - T) < 1e-9, f"{T} s is not a whole number of {h} s steps"
    sT = np.sqrt(2 * (W**2 * DR / 4) * h)
    sR = np.sqrt(2 * DR * h)
    x = np.tile(-np.sqrt(r_launch**2 - b**2), (k, 1))
    y = np.tile(b, (k, 1))
    th = np.zeros((k, n))
    phi = np.zeros((k, n))
    vL, vR = np.empty((k, n)), np.empty((k, n))
    alive = np.ones((k, n), bool)
    res = {"enter": np.zeros((k, n), bool), "closest": np.full((k, n), np.inf)}
    for key in ("t", "x", "y", "theta", "Phi"):
        res[key] = np.full((k, n), np.nan)
    track = [np.stack([x, y])] if keep else None
    for i in range(steps):
        if rng is None:
            xi = np.zeros((3, n))
        else:
            xi = rng.standard_normal((m, 3, n)).sum(axis=0) / np.sqrt(m)
            if flip:
                xi[1:] *= -1
        c, s = np.cos(th), np.sin(th)
        for j, field in enumerate(fields):
            vL[j] = field(
                x[j] - W / 2 * s[j], y[j] + W / 2 * c[j]
            )  # left node r + (W/2) n
            vR[j] = field(x[j] + W / 2 * s[j], y[j] - W / 2 * c[j])
        turn = Cw * (vR - vL) / W
        # Drift written exactly as in run, so with the noise off the two agree bit for bit
        xn = x + h * (vL + vR) / 2 * c + sT * xi[0]
        yn = y + h * (vL + vR) / 2 * s + sT * xi[1]
        thn = th + h * (w + turn) + sR * xi[2]

        # Events on this step's straight segment, the same algebra as events()
        dx, dy = xn - x, yn - y
        A2 = dx**2 + dy**2
        B = x * dx + y * dy
        disc = B**2 - A2 * (x**2 + y**2 - R**2)
        f = (-B + np.sqrt(np.maximum(disc, 0))) / A2  # larger root of |p + f d| = R
        out = alive & (disc > 0) & (f > 0) & (f <= 1)
        sc = np.clip(
            -B / A2, 0, np.where(out, f, 1)
        )  # nearest point to the center, cut at an exit
        d = np.hypot(x + sc * dx, y + sc * dy)
        res["closest"] = np.where(alive, np.minimum(res["closest"], d), res["closest"])
        res["enter"] |= alive & (d < a)
        if out.any():
            for key, q0, q1 in (
                ("t", h * i, h * (i + 1)),
                ("x", x, xn),
                ("y", y, yn),
                ("theta", th, thn),
            ):
                res[key][out] = (q0 + f * (q1 - q0))[out]
            res["Phi"][out] = (phi + f * h * turn)[out]
        alive &= ~out
        x, y, th, phi = xn, yn, thn, phi + h * turn
        if keep:
            track.append(np.stack([x, y]))
        if not alive.any():
            break
    if keep:
        res["path"] = np.array(track)  # [step, x or y, row, launch]
    return res


def summary(res, nrep):
    """one value per replicate: offset means of entry, or means over the replicate's both-exit pairs"""
    ctl, hil = (res["enter"][j].reshape(nrep, -1) for j in (0, 1))
    both = ~np.isnan(res["t"][0]) & ~np.isnan(res["t"][1])

    def over_pairs(q):
        return np.nanmean(np.where(both, q, np.nan).reshape(nrep, -1), axis=1)

    dth = (res["theta"][1] - res["theta"][0] + np.pi) % (2 * np.pi) - np.pi
    return {
        "ctrl": ctl.mean(1),
        "hill": hil.mean(1),
        "dp": hil.mean(1) - ctl.mean(1),
        "avoid": (ctl & ~hil).mean(1),
        "new": (~ctl & hil).mean(1),
        "dth": over_pairs(np.abs(dth)),
        "phi": over_pairs(np.abs(res["Phi"][1])),
        "d": over_pairs(np.hypot(res["x"][1] - res["x"][0], res["y"][1] - res["y"][0])),
        "dt": over_pairs(res["t"][1] - res["t"][0]),
        "both": both.sum(),
        "noexit": np.isnan(res["t"]).sum(axis=1),
    }


def mse(q):
    """mean and standard error over replicates; the single noise-off replicate is exact"""
    return q.mean(), (q.std(ddof=1) / np.sqrt(q.size) if q.size > 1 else 0.0)


def gap(p, q):
    """largest |p - q| where both are finite; the two must exit (or not) together"""
    assert (np.isnan(p) == np.isnan(q)).all(), "one run exits and its partner does not"
    return np.abs(p - q)[~np.isnan(p)].max(initial=0.0)


def blist(b):
    return ", ".join(f"{x:g}" for x in b) if len(b) else "none"


def tag(w):
    return format(w, "+g") if w else "0"


fields = (uniform, hill(A))
noisy = [(DR, w) for DR in DRs[1:] for w in ws]
root = np.random.SeedSequence(seed)
main_seq = dict(zip(noisy, root.spawn(len(noisy))))

print(
    "radial hill with noise: A = 2 µm/s vs its matched uniform control (A = 0), paired increments"
)
print(
    f"  v0(r) = {v:g} + A max(1 - (r/{rf:g})², 0)³ µm/s; W = {W:g} µm, Cw = {Cw:+d}; disk r < {a:g} µm, "
    f"exit circle r = {R:g} µm"
)
print(
    f"  launch r0 = {r0:g} µm at (-sqrt(r0² - b²), b), heading +x; {bs.size} offsets b = {bs[0]:g}..{bs[-1]:g} µm; "
    f"Omega0 = 0, ±{w0:g} rad/s"
)
print(
    f"  h = {h:g} s, limit {T:g} s; D_R = {', '.join(f'{DR:g}' for DR in DRs)} 1/s, "
    f"D_T = W² D_R / 4 = {', '.join(f'{W**2 * DR / 4:g}' for DR in DRs)} µm²/s"
)
print(
    f"  each noisy (D_R, Omega0): K = {K} replicates x {bs.size} offsets = {K * bs.size} paired launches; "
    f"streams spawned from SeedSequence({seed})"
)
print()

# %% every setting; row 0 of each result is the control, row 1 the hill
res, st = {}, {}
for DR in DRs:
    for w in ws:
        if DR == 0:
            res[DR, w] = simulate(bs, w, 0.0, fields)
            st[DR, w] = summary(res[DR, w], 1)
        else:
            res[DR, w] = simulate(
                np.tile(bs, K), w, DR, fields, np.random.default_rng(main_seq[DR, w])
            )
            st[DR, w] = summary(res[DR, w], K)

# Noise-off baseline at the new launch radius, beside Week 8's launch on r = R
base_R = {w: simulate(bs, w, 0.0, fields, r_launch=R) for w in ws}
print(
    f"noise off: launch at r0 = {r0:g} µm (this study) vs on r = R = {R:g} µm (Week 8, recomputed here)"
)
print(
    f"  {'Omega0':>7}{'launch':>8}{'control':>9}{'hill':>7}   control entrants now avoiding / "
    "control misses now entering (b, µm)"
)
for w in ws:
    for rl, r in ((R, base_R[w]), (r0, res[0.0, w])):
        c, f = r["enter"]
        print(
            f"  {tag(w):>7}{rl:8g}{c.sum():6d}/{bs.size}{f.sum():4d}/{bs.size}   "
            f"{blist(bs[c & ~f])} / {blist(bs[~c & f])}"
        )
print()

# %% primary result
print(
    f"primary result: P(enter before first exit or {T:g} s), every offset weighted 1/{bs.size}; "
    "± is 1 SE over replicates"
)
print(
    "  dp = P(hill) - P(control) = P(new) - P(avoid); avoid = control enters, hill does not; "
    "new = control misses, hill enters"
)
print(
    f"  {'D_R':>5}{'Omega0':>7}{'control':>19}{'hill':>19}{'dp':>20}{'95% interval':>23}"
    f"{'avoid':>19}{'new':>19}{'no exit c/h':>14}"
)
for DR in DRs:
    for w in ws:
        s = st[DR, w]
        row = f"  {DR:5g}{tag(w):>7}"
        for key in ("ctrl", "hill", "dp"):
            mu, se = mse(s[key])
            row += (
                f"{mu:+11.4f} ± {se:.4f}" if key == "dp" else f"{mu:10.4f} ± {se:.4f}"
            )
        mu, se = mse(s["dp"])
        row += f"   [{mu - 1.96 * se:+.4f}, {mu + 1.96 * se:+.4f}]"
        for key in ("avoid", "new"):
            mu2, se2 = mse(s[key])
            row += f"{mu2:10.4f} ± {se2:.4f}"
        row += f"{s['noexit'][0]:9d}/{s['noexit'][1]}"
        print(row)
print(
    f"  noise-off rows are one exact run per offset (fractions of {bs.size}); noisy rows have "
    f"{K * bs.size} paired launches each, no-exit counts out of {K * bs.size}"
)
print()

print(
    "chirality: differences between independent ensembles, SE added in quadrature (+0.1 vs -0.1 is in check 3)"
)
for DR in DRs[1:]:
    parts = []
    for p, q in ((w0, 0.0), (-w0, 0.0)):
        (m1, s1), (m2, s2) = mse(st[DR, p]["dp"]), mse(st[DR, q]["dp"])
        se = np.hypot(s1, s2)
        parts.append(
            f"dp({tag(p)}) - dp({tag(q)}) = {m1 - m2:+.4f} ± {se:.4f} (z = {(m1 - m2) / se:+.2f})"
        )
    print(f"  D_R = {DR:g}: " + "; ".join(parts))
    pooled = (mse(st[DR, w0]["dp"])[0] + mse(st[DR, -w0]["dp"])[0]) / 2
    se_pool = np.hypot(mse(st[DR, w0]["dp"])[1], mse(st[DR, -w0]["dp"])[1]) / 2
    m0, s0 = mse(st[DR, 0.0]["dp"])
    print(
        f"    chiral pooled (±{w0:g}): dp = {pooled:+.4f} ± {se_pool:.4f}; minus nonchiral "
        f"{pooled - m0:+.4f} ± {np.hypot(se_pool, s0):.4f}"
    )
print()

# %% exit disturbance
print("exit disturbance over pairs in which both runs exit; ± is 1 SE over replicates")
print(
    "  dθ = hill minus control exit heading, wrapped to [-180, 180) deg; d = distance between exit points;"
)
print(
    "  Phi = field turning accumulated along the hill path to its exit (the control's is 0), so unlike dθ it"
)
print("  holds no random rotation; dt = hill minus control exit time")
print(
    f"  {'D_R':>5}{'Omega0':>7}{'both exit':>15}{'mean |dθ| (deg)':>19}{'mean |Phi| (deg)':>19}"
    f"{'mean d (µm)':>19}{'mean dt (s)':>19}"
)
for DR in DRs:
    for w in ws:
        s = st[DR, w]
        total = res[DR, w]["t"].shape[1]
        row = f"  {DR:5g}{tag(w):>7}{s['both']:>9d}/{total:<5d}"
        for key, scale, fmt in (
            ("dth", np.degrees(1), ".2f"),
            ("phi", np.degrees(1), ".2f"),
            ("d", 1, ".3f"),
            ("dt", 1, "+.3f"),
        ):
            mu, se = mse(s[key] * scale)
            se = format(se, fmt.lstrip("+"))
            row += f"{format(mu, fmt):>{16 - len(se)}} ± {se}"
        print(row)
print()

# Entry probability per offset, the input to every offset mean above
for DR in DRs[1:]:
    print(
        f"P(enter) per offset, D_R = {DR:g} 1/s; {K} runs per entry, so SE <= {0.5 / np.sqrt(K):.3f}"
    )
    print(f"  {'b (µm)':>7}" + "".join(f"{'Omega0 = ' + tag(w):>20}" for w in ws))
    print(f"  {'':>7}" + f"{'control':>11}{'hill':>9}" * 3)
    for p, b in enumerate(bs):
        row = f"  {b:7g}"
        for w in ws:
            c, f = (res[DR, w]["enter"][j].reshape(K, -1)[:, p].mean() for j in (0, 1))
            row += f"{c:11.4f}{f:9.4f}"
        print(row)
    print()

# %% check 1: noise off, the stepping code against Week 8's run + events
worst, worst_phi = 0.0, 0.0
for rl, got in ((r0, {w: res[0.0, w] for w in ws}), (R, base_R)):
    for w in ws:
        for j, field in enumerate(fields):
            t, x, y, th = run(bs, w, field=field, r_launch=rl)
            ev = [events(t, x[:, p], y[:, p], th[:, p]) for p in range(bs.size)]
            assert all(
                (e[0] is not None) == got[w]["enter"][j, p] for p, e in enumerate(ev)
            ), "entry differs"
            assert all(e[2] is not None for e in ev), "noise-off run without exit"
            worst = max(worst, gap(np.array([e[1] for e in ev]), got[w]["closest"][j]))
            for q, key in enumerate(("t", "x", "y", "theta")):
                worst = max(worst, gap(np.array([e[2][q] for e in ev]), got[w][key][j]))
            phi_w8 = np.array(
                [e[2][3] - w * e[2][0] for e in ev]
            )  # Week 8's Phi = theta_exit - Omega0 t_exit
            worst_phi = max(worst_phi, gap(phi_w8, got[w]["Phi"][j]))
counts = [int(base_R[w]["enter"][j].sum()) for w in ws for j in (0, 1)]
print(
    f"check 1, noise off: stepping code vs Week 8's run + events, launch at r0 = {r0:g} and at R = {R:g} µm, "
    f"{2 * 2 * 3 * bs.size} runs"
)
print(
    f"  entry identical; largest gap in closest approach and exit t, x, y, theta = {worst:.1e}; "
    f"accumulated Phi vs theta_exit - Omega0 t_exit = {worst_phi:.1e} rad"
)
print(
    f"  launch on R reproduces Week 8's published entries (control, hill) for Omega0 = 0, +0.1, -0.1: {counts}"
)
assert worst < 1e-12 and worst_phi < 1e-12
assert counts == [8, 4, 8, 5, 8, 5], "Week 8's published entry counts not reproduced"

# Controls at r0 against the exact path: a straight line, or a circle of radius v/|Omega0| centered at
# launch + (v/Omega0) n with n = (0, 1)
x0 = -np.sqrt(r0**2 - bs**2)
margin = np.inf
for w in ws:
    exact = np.abs(bs) if w == 0 else np.abs(np.hypot(x0, bs + v / w) - v / abs(w))
    assert ((exact < a) == res[0.0, w]["enter"][0]).all(), (
        "control entry differs from the exact path"
    )
    margin = min(margin, np.abs(exact - a).min())
    if w > 0:
        lo = bs[exact < a]
print(
    f"  controls at r0 match the exact straight or circular path at all {3 * bs.size} launches; "
    f"smallest exact margin {margin:.3f} µm; Omega0 = +{w0:g} enters for b = {lo[0]:g}..{lo[-1]:g}"
)

# Paths that never reach the hill must be unchanged
far = np.abs(bs) >= rf + W / 2
far_gap = max(
    gap(res[0.0, 0.0][key][0][far], res[0.0, 0.0][key][1][far])
    for key in ("t", "x", "y", "theta")
)
print(
    f"  Omega0 = 0, |b| >= {rf + W / 2:g} µm (nodes never inside r < {rf:g}): hill vs control exit gap = {far_gap:g}"
)
assert far_gap == 0
print()

# %% check 2: A = 0 through hill() with identical noise must reproduce the uniform control
zero_seq = root.spawn(len(noisy))
z_gap, z_ent = 0.0, True
for (DR, w), sq in zip(noisy, zero_seq):
    z = simulate(
        np.tile(bs, K_check), w, DR, (uniform, hill(0.0)), np.random.default_rng(sq)
    )
    z_ent &= bool((z["enter"][0] == z["enter"][1]).all())
    z_gap = max(
        [z_gap]
        + [
            gap(z[key][0], z[key][1])
            for key in ("closest", "t", "x", "y", "theta", "Phi")
        ]
    )
print(
    f"check 2, A = 0 through hill() vs uniform(), identical increments: {K_check} replicates x {bs.size} offsets "
    f"for each of the {len(noisy)} noisy settings"
)
print(
    f"  entry identical: {z_ent}; largest gap in closest approach and every exit quantity = {z_gap:g}"
)
assert z_ent and z_gap == 0
print()

# %% check 3: mirror (b, Omega0) to (-b, -Omega0)
# pathwise: same seed, x increments kept, y and angle increments negated
mirror_cases = [(DR, w) for DR in DRs[1:] for w in ws[:2]]
m_gap = 0.0
for (DR, w), sq in zip(mirror_cases, root.spawn(len(mirror_cases))):
    p = simulate(np.tile(bs, K_mirror), w, DR, fields, np.random.default_rng(sq))
    q = simulate(
        np.tile(-bs, K_mirror), -w, DR, fields, np.random.default_rng(sq), flip=True
    )
    assert (p["enter"] == q["enter"]).all(), "mirror changed an entry"
    m_gap = max(
        m_gap,
        gap(p["closest"], q["closest"]),
        gap(p["t"], q["t"]),
        gap(p["x"], q["x"]),
        gap(p["y"], -q["y"]),
        gap(p["theta"], -q["theta"]),
        gap(p["Phi"], -q["Phi"]),
    )
print(
    f"check 3, mirror (b, Omega0) to (-b, -Omega0); pathwise, {K_mirror} replicates for each of "
    f"D_R = {DRs[1]:g}, {DRs[2]:g} and Omega0 = 0, +{w0:g}, reflected increments"
)
print(
    f"  same entry for every run; largest |closest - closest'|, |t - t'|, |x - x'|, |y + y'|, |theta + theta'|, "
    f"|Phi + Phi'| = {m_gap:.1e}"
)
assert m_gap < 1e-12
print(
    "  statistical, main ensembles (independent streams, so each reflected pair is counted once):"
)
for DR in DRs[1:]:
    parts = []
    for key, name in (("ctrl", "P(control)"), ("hill", "P(hill)"), ("dp", "dp")):
        (m1, s1), (m2, s2) = mse(st[DR, w0][key]), mse(st[DR, -w0][key])
        parts.append(
            f"{name} {m1 - m2:+.4f} ± {np.hypot(s1, s2):.4f} (z = {(m1 - m2) / np.hypot(s1, s2):+.2f})"
        )
    print(f"    D_R = {DR:g}, Omega0 +{w0:g} minus -{w0:g}: " + "; ".join(parts))
print()

# %% check 4: event resolution; each launch keeps one Brownian path, sampled at h/4, h/2 and h
ref_cases = [(DR, w) for DR in DRs for w in (ws[:2] if DR else ws)]
print(
    f"check 4, event resolution: h, h/2 and h/4 follow one Brownian path per launch, h/2 and h using sums of "
    f"2 and 4 increments drawn at h/4; {K_ref} replicates x {bs.size} offsets per noisy case"
)
print(
    "  'vs h/4' = paired change from the h/4 run on the same paths, ± 1 SE over replicates; "
    f"flips are out of {K_ref * bs.size} runs per row"
)
print(
    f"  {'D_R':>5}{'Omega0':>7}{'h (s)':>8}{'control':>9}{'hill':>8}{'dp':>9}{'flips vs h/4 (c, h)':>21}"
    f"{'control vs h/4':>19}{'hill vs h/4':>19}{'dp vs h/4':>19}"
)
for (DR, w), sq in zip(ref_cases, root.spawn(len(ref_cases))):
    runs = []
    for hh, m in ((h, 4), (h / 2, 2), (h / 4, 1)):
        rng = np.random.default_rng(sq) if DR else None
        r = simulate(np.tile(bs, K_ref) if DR else bs, w, DR, fields, rng, h=hh, m=m)
        runs.append((hh, r, summary(r, K_ref if DR else 1)))
    fine, s_fine = runs[-1][1], runs[-1][2]
    if DR == 0:
        assert all((r["enter"] == fine["enter"]).all() for _, r, _ in runs), (
            "noise-off entry changed with h"
        )
        continue
    for hh, r, s in runs:
        flips = (r["enter"] != fine["enter"]).sum(axis=1)
        row = (
            f"  {DR:5g}{tag(w):>7}{hh:8g}{s['ctrl'].mean():9.4f}{s['hill'].mean():8.4f}{s['dp'].mean():+9.4f}"
            f"{flips[0]:>14d}, {flips[1]:<5d}"
        )
        for key in ("ctrl", "hill", "dp"):
            mu, se = mse(s[key] - s_fine[key])
            row += f"{mu:+10.4f} ± {se:.4f}"
        print(row)
    print(
        f"  {'':12}main-run SE at h = {h:g} s for comparison: "
        + ", ".join(
            f"{name} {mse(st[DR, w][key])[1]:.4f}"
            for key, name in (("ctrl", "control"), ("hill", "hill"), ("dp", "dp"))
        )
    )
close_gap = min(np.abs(res[0.0, w]["closest"] - a).min() for w in ws)
print(
    f"  noise off, all {3 * bs.size} launch pairs: no entry changes at h/2 or h/4 (asserted); smallest "
    f"|closest - a| at h = {h:g} s is {close_gap:.3f} µm"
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
gray, light, dark, ink = "#9c9a92", "#6aabf1", "#0f4a96", "#52514e"
chir = {
    0.0: "#257de0",
    w0: "#f47230",
    -w0: "#00b894",
}  # categorical slots 1-3, validated all-pairs
mk = {0.0: "o", w0: "^", -w0: "v"}
ring = np.linspace(0, 2 * np.pi, 400)
central = bs[np.abs(bs) < a]  # the noise-off control entrants at Omega0 = 0

fig = plt.figure(figsize=(12, 18.5), layout="constrained")
gs = fig.add_gridspec(4, 2, height_ratios=[1.25, 0.8, 0.8, 0.85])

# (a), (b): one replicate of paired paths for the central offsets
for j, (DR, sq) in enumerate(zip(DRs[1:], root.spawn(2))):
    ex = simulate(central, 0.0, DR, fields, np.random.default_rng(sq), keep=True)
    ax = fig.add_subplot(gs[0, j])
    ax.fill(
        rf * np.cos(ring),
        rf * np.sin(ring),
        fc=light + "26",
        ec="none",
        label=f"Hill region, $r$ < {rf:g} µm",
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
        label=f"Exit circle, $r$ = {R:g} µm",
    )
    ax.plot(
        r0 * np.cos(ring),
        r0 * np.sin(ring),
        color=ink,
        lw=0.8,
        ls=(0, (3, 3)),
        label=f"Launch circle, $r$ = {r0:g} µm",
    )
    for row, color, lw, z in ((0, gray, 1.0, 2), (1, dark, 1.2, 3)):
        for p in range(central.size):
            te = ex["t"][row, p]
            k = int(np.ceil(te / h)) + 1 if not np.isnan(te) else ex["path"].shape[0]
            ax.plot(
                ex["path"][:k, 0, row, p],
                ex["path"][:k, 1, row, p],
                color=color,
                lw=lw,
                zorder=z,
            )
            ax.plot(*ex["path"][0, :, row, p], "o", color=ink, ms=3, zorder=4)
    ax.plot([], [], color=gray, lw=1.0, label="Uniform control")
    ax.plot(
        [], [], color=dark, lw=1.2, label=f"Hill, $A$ = {A:g} µm/s, same increments"
    )
    ax.set_aspect("equal")
    ax.set(xlim=(-11, 11), ylim=(-11, 11), xlabel="$x$ (µm)", ylabel="$y$ (µm)")
    ax.grid(True, color="#e6e5e0", lw=0.8)
    ax.set_title(
        f"({'ab'[j]}) $D_R$ = {DR:g} s$^{{-1}}$, $\\Omega_0$ = 0: one replicate, b = {central[0]:g} to "
        f"{central[-1]:g} µm\nEntering: control {ex['enter'][0].sum()}/{central.size}, "
        f"hill {ex['enter'][1].sum()}/{central.size}"
    )
    if j == 0:
        ax.legend(loc="lower left", fontsize=8, framealpha=0.95)

# (c)-(f): entry probability per offset; Omega0 = -0.1 drawn at -b on the +0.1 panels
for i, DR in enumerate(DRs[1:]):
    for j, w in enumerate(ws[:2]):
        ax = fig.add_subplot(gs[1 + i, j])
        for row, color, m, name in (
            (0, gray, "o", "Uniform control"),
            (1, dark, "s", f"Hill, $A$ = {A:g} µm/s"),
        ):
            p = res[DR, w]["enter"][row].reshape(K, -1).mean(0)
            ax.errorbar(
                bs,
                p,
                yerr=1.96 * np.sqrt(p * (1 - p) / K),
                fmt=m + "-",
                color=color,
                lw=1,
                ms=4,
                elinewidth=0.8,
                capsize=0,
                label=f"{name}, $\\Omega_0$ = {tag(w)}",
            )
            ax.step(
                bs,
                res[0.0, w]["enter"][row].astype(float),
                where="mid",
                color=color,
                lw=0.9,
                ls=(0, (2, 2)),
                alpha=0.9,
                label=f"{name}, noise off",
            )
            if w:
                pm = res[DR, -w]["enter"][row].reshape(K, -1).mean(0)
                ax.plot(
                    -bs,
                    pm,
                    m,
                    mfc="white",
                    mec=color,
                    mew=1.1,
                    ms=7,
                    zorder=1,
                    label=f"{name}, $\\Omega_0$ = {tag(-w)} at $-b$",
                )
        dp, se = mse(st[DR, w]["dp"])
        ax.set(
            xlabel="Launch offset $b$ (µm)",
            ylabel="P(center enters disk)",
            ylim=(-0.03, 1.05),
        )
        ax.grid(True, color="#e6e5e0", lw=0.8)
        ax.set_title(
            f"({'cdef'[2 * i + j]}) $D_R$ = {DR:g} s$^{{-1}}$, $\\Omega_0$ = {tag(w)}: entry probability "
            f"by offset\nOffset mean: control {st[DR, w]['ctrl'].mean():.3f}, hill "
            f"{st[DR, w]['hill'].mean():.3f}, change {dp:+.3f} ± {1.96 * se:.3f} (95%)"
        )
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)

# (g), (h): offset means against noise level, by chirality
xs = np.arange(len(DRs))
for j in range(2):
    ax = fig.add_subplot(gs[3, j])
    ax.axhline(0, color=ink, lw=0.8)
    for n, w in enumerate(ws):
        off = (n - 1) * 0.12
        if j == 0:
            mus, ses = zip(*(mse(st[DR, w]["dp"]) for DR in DRs))
            ax.errorbar(
                xs + off,
                mus,
                yerr=1.96 * np.array(ses),
                fmt=mk[w] + "-",
                color=chir[w],
                lw=1,
                ms=7,
                capsize=3,
                label=f"$\\Omega_0$ = {tag(w)} rad/s",
            )
        else:
            for key, fill, sign in (("avoid", True, -1), ("new", False, 1)):
                mus, ses = zip(*(mse(st[DR, w][key]) for DR in DRs))
                ax.errorbar(
                    xs + off,
                    sign * np.array(mus),
                    yerr=1.96 * np.array(ses),
                    fmt=mk[w],
                    color=chir[w],
                    mfc=chir[w] if fill else "white",
                    ms=7,
                    capsize=3,
                    lw=1,
                    label=f"$\\Omega_0$ = {tag(w)}: "
                    + ("−P(avoid)" if fill else "P(new)"),
                )
    ax.set_xticks(
        xs,
        [
            f"{DR:g}" + ("\n(noise off)" if DR == 0 else f"\n(memory {1 / DR:g} s)")
            for DR in DRs
        ],
    )
    ax.set_xlabel("Rotational diffusion $D_R$ (s$^{-1}$)")
    ax.grid(True, color="#e6e5e0", lw=0.8, axis="y")
    if j == 0:
        ax.set(ylabel="Change in entry probability, hill − control")
        ax.set_title(
            "(g) Primary result: offset-averaged change in entry probability\n"
            "95% intervals from independent replicates (noise off: exact)"
        )
        ax.legend(loc="center", fontsize=8.5, framealpha=0.95)
    else:
        ax.set(ylabel="Probability per launch pair")
        ax.set_title(
            "(h) Both directions: control entrants kept out (plotted negative)\n"
            "and control misses brought in (positive)"
        )
        ax.legend(loc="center", fontsize=8, ncol=3, framealpha=0.95)
fig.suptitle(
    rf"Radial hill $v_0(r)$ = {v:g} + {A:g}$\,\max(1-(r/{rf:g})^2,0)^3$ µm/s vs uniform control, "
    rf"straight wiring, launch at $r$ = {r0:g} µm; $D_T = W^2 D_R/4$, paired Brownian increments",
    fontsize=11,
)
fig.savefig("figures/radial_noise.png")
print("saved figures/radial_noise.png")
