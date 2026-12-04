"""14, one comparison figure for Weeks 8-13, drawn from the saved outputs
Which changes to the propulsion field or wiring alter where particles go, and what happens to their
outgoing motion, escape time or beam width? Each row of the figure takes one study: the radial hill
with noise and chirality (Weeks 8-9), the tilted hill and the wiring comparison (Weeks 10-11), and
the parabolic lens with a spread of launch headings (Weeks 12-13).

Nothing is simulated here. Every plotted number is read from a week's saved terminal output and
printed again beside the line it came from; the header lines of that file hold its run settings.
The weekly scripts reproduce their outputs byte for byte, so rerunning one of them and then this
file redraws the figure from source.

Two kinds of number are not read from a file. The tutor's independent Week 13 results, relayed in
the Week 14 brief, are typed in below and drawn with their own marker. A few values are derived here
from numbers that were read (time-step extrapolations, the width law and its interpolated
tolerances), and the output marks them as derived.

The model parameters are illustrative throughout; nothing here is a measurement.
"""

import os
import re

import matplotlib.pyplot as plt
import numpy as np

files = {
    8: "radial_field_output.txt",
    9: "radial_noise_output.txt",
    10: "directional_output.txt",
    11: "retention_output.txt",
    13: "beam_focus_output.txt",
}
text = {}
for wk, f in files.items():
    with open(f, encoding="utf-8") as fh:
        text[wk] = fh.read().splitlines()


def find(wk, s):
    """number (from 1) of the one line in week wk's output that contains s"""
    hits = [i + 1 for i, line in enumerate(text[wk]) if s in line]
    assert len(hits) == 1, f"{files[wk]}: {len(hits)} lines contain {s!r}"
    return hits[0]


def cols(wk, n):
    return text[wk][n - 1].split()


def grab(wk, n, pattern):
    """regex groups of line n in week wk's output, as floats"""
    m = re.search(pattern, text[wk][n - 1])
    assert m, f"{files[wk]} line {n}: no match for {pattern!r}"
    return [float(g) for g in m.groups()]


# %% read

# Week 8 summary, noise off, launch on r = 10 µm; rows keyed (Omega0, A) [radial_field_output.txt]
w8 = {}
n0 = find(8, "Q1 + Q2 summary") + 3
for n in range(n0, n0 + 9):
    c = cols(8, n)
    enter, ctrl = int(c[2].split("/")[0]), int(c[3].split("/")[0])
    w8[float(c[0]), float(c[1])] = {
        "cut": (ctrl - enter) / 32,
        "dth": float(c[8]),
        "line": n,
    }
assert all(
    w8[om, 0.0]["cut"] == 0 and w8[om, 0.0]["dth"] == 0 for om in (0.0, 0.1, -0.1)
)

# Week 9 primary and exit tables, A = 2 µm/s, launch r0 = 9 µm; rows keyed (D_R, Omega0) [radial_noise_output.txt]
w9 = {}
n0 = find(9, "D_R Omega0            control") + 1
for n in range(n0, n0 + 9):
    c = cols(9, n)
    w9[float(c[0]), float(c[1])] = {
        "pc": float(c[2]),
        "ph": float(c[5]),
        "dp": float(c[8]),
        "se": float(c[10]),
        "line": n,
    }
n0 = find(9, "mean |Phi| (deg)") + 1
for n in range(n0, n0 + 9):
    c = cols(9, n)
    w9[float(c[0]), float(c[1])].update(
        both=c[2], dth=float(c[3]), dse=float(c[5]), phi=float(c[6]), xline=n
    )
chi = {}
for dr in (0.04, 0.4):
    n = find(9, f"D_R = {dr:g}: dp(+0.1) - dp(0)") + 1
    chi[dr] = grab(9, n, r"minus nonchiral ([-+]?[\d.]+) ± ([\d.]+)") + [n]
n0, n1 = find(9, "flips vs h/4 (c, h)") + 1, find(9, "noise off, all 96 launch pairs")
rows9 = [n for n in range(n0, n1) if cols(9, n)[0] in ("0.04", "0.4")]
ddp = max(abs(float(cols(9, n)[-3])) for n in rows9)

# Week 10, eps = +0.75: transmission and mean residence per side, then per-offset pairs [directional_output.txt]
w10 = {}
for side in ("left", "right"):
    n = find(10, f"eps = +0.75  {side}")
    c = cols(10, n)
    w10[side] = {"trans": c[4], "res": float(c[8]), "line": n}
n_dres = find(10, "field          mean dres") + 4
assert cols(10, n_dres)[2] == "+0.75"
dres = float(cols(10, n_dres)[3])
n_ext = find(10, "extrapolated 2E(h/4)")
dres_ext = grab(10, n_ext, r"mean dres ([-+]?[\d.]+) s")[0]
n_fine = find(10, "check 5, 160 offsets") + 1
fine = grab(10, n_fine, r"left (\d+)/(\d+), right (\d+)/(\d+)")
n0 = find(10, "b (µm)    far x") + 1
off10 = np.array(
    [[float(cols(10, n)[i]) for i in (0, 3, 6, 7)] for n in range(n0, n0 + 32)]
)
b10, resL, resR, res0 = off10.T
lines10 = (n0, n0 + 31)

# Week 11: noise-off counts and mean tau, noisy entry and escape, same-launch differences [retention_output.txt]
conds = ("uniform", "straight", "crossed")
w11 = {}
for cond in conds:
    n = find(11, f"{cond:9}:")
    m_off, tau_off = grab(11, n, r"(\d+)/32 enter.*mean ([\d.]+) s;")
    w11[cond] = {"p_off": m_off / 32, "tau_off": tau_off, "line_off": n}
n0 = find(11, "entered            missed") + 1
for n in range(n0, n0 + 3):
    c = cols(11, n)
    w11[c[0]].update(p=float(c[1]), pse=float(c[3]), line_p=n)
n0 = find(11, "entrants                S(5 s)") + 1
for n in range(n0, n0 + 3):
    c = cols(11, n)
    w11[c[0]].update(entrants=int(c[1]), tau=float(c[-5]), tse=float(c[-3]), line_tau=n)
pair = {}
n0 = find(11, "same launches entering under both conditions") + 1
for n in range(n0, n0 + 3):
    key = text[11][n - 1].split(":")[0].strip()
    pair[key] = grab(
        11,
        n,
        r"(\d+) launches; means ([\d.]+), ([\d.]+) s; difference ([-+][\d.]+) ± ([\d.]+) s",
    ) + [n]
gain = {}
n0 = find(11, "paired differences in P(enter)") + 1
for n in range(n0, n0 + 3):
    key = text[11][n - 1].split(":")[0].strip()
    gain[key] = grab(
        11,
        n,
        r": ([-+][\d.]+) ± ([\d.]+); enter only under \w+ (\d+), only under \w+ (\d+)",
    ) + [n]
n0 = find(11, "change vs h/4, same launches") + 1
ref11 = [cols(11, n) for n in range(n0, n0 + 9)]
lines11r = (n0, n0 + 8)
p_h4 = {c[1]: float(c[2]) for c in ref11 if c[0] == "0.0025"}
dP11 = max(abs(float(c[2]) - p_h4[c[1]]) for c in ref11)
dtau11 = max(abs(float(c[7])) for c in ref11)

# Weeks 12-13, a = 1 µm beam: f0, kappa, sampled heading RMS, spread table, h refinement [beam_focus_output.txt]
n_f0 = find(13, "near-axis prediction f0")
f0 = grab(13, n_f0, r"= ([\d.]+) µm,")[0]
n_k = find(13, "near-focus estimate")
kappa = grab(13, n_k, r"kappa = pi/\(2 f0\) = ([\d.]+) 1/µm")[0]
n_lw = find(13, "a = 1 µm: launch width")
w_launch = grab(13, n_lw, r"launch width ([\d.]+) µm")[0]
q = grab(13, find(13, "sampled RMS s sqrt"), r"= ([\d.]+) s$")[0]
n0 = find(13, "s (deg)   x_min (µm)") + 1
spr = np.array([[float(x) for x in cols(13, n)[:5]] for n in range(n0, n0 + 4)])
s13, xmin, shift, wmin, ratio = spr.T
gains = np.array([float(cols(13, n)[6]) for n in range(n0 + 1, n0 + 4)])
lines13 = (n0, n0 + 3)
w0 = wmin[0]
n0 = find(13, "Week 13 refinement; change in x_min") + 2
href = np.array([[float(x) for x in cols(13, n)] for n in range(n0, n0 + 5)])
lines13h = (n0, n0 + 4)
assert np.allclose(href[:, 0], [0.01, 0.005, 0.0025, 0.00125, 0.000625])
n_unif = find(13, "exact width")
w_unif = grab(13, n_unif, r"([\d.]+) µm at x = 0, ([\d.]+) at x = f0")

# The tutor's independent Week 13 results on the same launch grid, relayed in the Week 14 brief; typed in, not read
tutor_ratio = {0.01: 1.0238, 0.05: 1.4844, 0.2: 4.5008}
tutor_shift = {0.05: 3.44e-7}

# %% derived values, and checks that the right columns were read

# Week 13 first-order extrapolation from the two finest steps, 2E(h/16) - E(h/8); columns 0.01, 0.05, 0.2 deg
ext_shift = 2 * href[4, 1::2] - href[3, 1::2]
ext_ratio = 2 * href[4, 2::2] - href[3, 2::2]

# Width law: w = sqrt(w0² + (G s)²), s = launched heading RMS = q x nominal spread; G from each spread
s_rms = np.radians(s13) * q
G_each = np.sqrt(wmin[1:] ** 2 - w0**2) / s_rms[1:]
assert np.abs(G_each - gains).max() < 1e-4, (
    "angle gain disagrees with the printed column"
)
G = G_each.mean()
tol = {
    r: np.degrees(w0 * np.sqrt(r**2 - 1) / G) for r in (1.1, np.sqrt(2), 2.0)
}  # interpolated, not run

for key, r in w9.items():
    assert abs(r["pc"] - r["ph"] + r["dp"]) < 1.5e-4, (
        key
    )  # columns rounded to 4 decimals
assert (
    abs(w9[0.0, 0.0]["dp"] + w8[0.0, 2.0]["cut"]) < 1e-4
    and abs(w9[0.0, 0.1]["dp"] + w8[0.1, 2.0]["cut"]) < 1e-4
)
assert (
    abs(resL.mean() - w10["left"]["res"]) < 1e-4
    and abs(resR.mean() - w10["right"]["res"]) < 1e-4
)
assert abs((resR - resL).mean() - dres) < 1e-4
for cond in conds:
    assert abs(w11[cond]["p"] * 64000 - w11[cond]["entrants"]) < 4, cond
assert pair["crossed - uniform"][0] == w11["uniform"]["entrants"]
assert pair["crossed - straight"][0] == w11["straight"]["entrants"]
assert np.allclose(shift, xmin - xmin[0], atol=1.1e-8)

# %% print, with sources

src = {wk: f.replace("_output.txt", "") for wk, f in files.items()}
print(
    "Weeks 8-13 synthesis: plotted values, each with the output line it was read from"
)
print("  e.g. radial_noise:19 = radial_noise_output.txt, line 19")
print(
    "  run settings: radial_field_output.txt:1-3, radial_noise_output.txt:1-5, directional_output.txt:1-5, "
    "retention_output.txt:1-5 + 48, beam_focus_output.txt:1-4 + 67"
)
print(
    "  'derived' = computed here from read values; 'tutor' = relayed in the Week 14 brief, not in any file"
)
print()

print(
    "(a, b) radial hill A = 2 µm/s vs matched uniform control, straight wiring, launch r0 = 9 µm"
)
print(
    "  reduction = P(enter r < 2 µm | control) - P(enter | hill) = -dp, each of 32 offsets weighted 1/32;"
)
print(
    "  noisy rows 64000 paired launches, ± 1 SE over 2000 replicates; noise-off rows exact (one run per offset)"
)
print(
    "  mean |dθ| = hill minus control exit heading on r = 10 µm, over pairs where both exit; |Phi| = field's own turning"
)
print(
    f"  {'D_R':>5} {'Omega0':>6}  {'P(ctrl)':>7}  {'P(hill)':>7}  {'reduction':>16}  {'mean |dθ| (deg)':>15}"
    f"  {'|Phi|':>5}  {'both exit':>11}  source"
)
for (dr, om), r in w9.items():
    red = f"{-r['dp']:.4f} ± {r['se']:.4f}" if dr else f"{-r['dp']:.4f} exact"
    dth = f"{r['dth']:.2f} ± {r['dse']:.2f}" if dr else f"{r['dth']:.2f} exact"
    om_s = "0" if om == 0 else f"{om:+.1f}"
    print(
        f"  {dr:>5g} {om_s:>6}  {r['pc']:>7.4f}  {r['ph']:>7.4f}  {red:>16}  {dth:>15}  {r['phi']:>5.2f}"
        f"  {r['both']:>11}  {src[9]}:{r['line']}, {r['xline']}"
    )
print(
    "  Week 8, A = 1 µm/s, noise off, launch on r = 10 µm (hollow markers): reduction, mean |dθ|"
)
for om in (0.0, 0.1, -0.1):
    r = w8[om, 1.0]
    om_s = "0" if om == 0 else f"{om:+.1f}"
    print(
        f"    Omega0 {om_s:>4}: {r['cut']:.4f} ({round(32 * r['cut'])}/32), {r['dth']:.2f} deg  {src[8]}:{r['line']}"
    )
print(
    f"  A = 2, noise off, Week 8 (r = 10) gives the same reductions: {w8[0.0, 2.0]['cut']:.4f}, "
    f"{w8[0.1, 2.0]['cut']:.4f}  {src[8]}:{w8[0.0, 2.0]['line']}, {w8[0.1, 2.0]['line']}"
)
for dr, (d, se, n) in chi.items():
    print(
        f"  chirality, D_R = {dr:g}: dp(±0.1 pooled) - dp(0) = {d:+.4f} ± {se:.4f}  {src[9]}:{n}"
    )
print(
    f"  event resolution: dp moves by at most {ddp:.4f} from h = 0.01 s to h/4 (paired)  {src[9]}:{rows9[0]}-{rows9[-1]}"
)
print()

print(
    "(c) tilted hill eps = +0.75, A = 2 µm/s, straight wiring, Omega0 = 0, noise off; h = 0.01 s"
)
print(
    "  transmitted = first exit through r = 10 µm on the far half; residence = time with the center in r < 6 µm;"
)
print("  means over all 32 launches, 8 of which never enter r < 6 (residence 0)")
for side, r in w10.items():
    print(
        f"    from the {side:5}: transmitted {r['trans']}, mean residence {r['res']:.4f} s  {src[10]}:{r['line']}"
    )
print(
    f"    right - left: {dres:+.5f} s  {src[10]}:{n_dres}; h -> 0 (extrapolated in that file) {dres_ext:+.5f} s"
    f"  {src[10]}:{n_ext}"
)
print(
    f"    0.1 µm grid: transmitted {fine[0]:.0f}/{fine[1]:.0f} left, {fine[2]:.0f}/{fine[3]:.0f} right  "
    f"{src[10]}:{n_fine}"
)
print(
    f"  per-offset residence (32 rows, plotted) {src[10]}:{lines10[0]}-{lines10[1]}; right < left at "
    f"{(resR < resL).sum()} offsets, equal at {(resR == resL).sum()}"
)
print()

print(
    "(d) symmetric hill A = 2 µm/s, Omega0 = 0: uniform control vs straight (Cw = +1) vs crossed (Cw = -1) wiring"
)
print(
    "  P(enter r < 2 µm): fraction of all launches (64000 at D_R = 0.04 1/s, ± 1 SE over replicates; 32 noise off)"
)
print(
    "  mean min(tau, 20 s): over entrants only, tau = entry to first later exit through r = 6 µm (± 1 SE)"
)
print(
    f"  {'':9}{'P(enter)':>17}{'entrants':>10}{'mean min(tau, 20 s)':>21}{'noise off':>22}  source"
)
for cond, r in w11.items():
    print(
        f"  {cond:9}{r['p']:>9.4f} ± {r['pse']:.4f}{r['entrants']:>10}{r['tau']:>13.3f} ± {r['tse']:.3f}"
        f"{round(32 * r['p_off']):>9}/32, {r['tau_off']:.3f} s  {src[11]}:{r['line_p']}, {r['line_tau']}, {r['line_off']}"
    )
for key in ("crossed - uniform", "crossed - straight", "straight - uniform"):
    m, a_, b_, d, se, n = pair[key]
    print(
        f"  same launches, {key}: {d:+.3f} ± {se:.3f} s over {m:.0f} launches (means {a_:.3f}, {b_:.3f} s)"
        f"  {src[11]}:{n:.0f}"
    )
for key in ("crossed - uniform", "crossed - straight"):
    d, se, only1, only2, n = gain[key]
    print(
        f"  entry, {key}: {d:+.4f} ± {se:.4f}; {only1:.0f} enter only under the first, {only2:.0f} only under the second"
        f"  {src[11]}:{n:.0f}"
    )
print(
    f"  resolution, h = 0.01 s vs h/4: P(enter) within {dP11:.4f}, same-launch mean min(tau, 20) within {dtau11:.4f} s"
    f"  {src[11]}:{lines11r[0]}-{lines11r[1]}"
)
print()

print(
    "(e, f) parabolic lens v0 = 2 + 0.15 y² µm/s, a = 1 µm beam, straight wiring, no noise; Euler h = 0.0025 s,"
)
print(
    f"  200 heights x 20 headings, planes refined to 1e-8 µm; near-axis f0 = {f0:.6f} µm  {src[13]}:{n_f0}"
)
print(
    f"  launched heading RMS = {q:g} x nominal s (midpoint headings); kappa = {kappa:.6f} 1/µm, "
    f"1/kappa = {1 / kappa:.4f} µm/rad  {src[13]}:{n_k}"
)
print(
    f"  {'s (deg)':>8}  {'x_min - f0 (µm)':>15}  {'shift (µm)':>10}  {'shift, h->0':>11}  {'tutor':>8}"
    f"  {'min width (µm)':>14}  {'/ s = 0':>7}  {'h->0':>7}  {'tutor':>6}"
)
for i, s in enumerate(s13):
    es = (
        f"{ext_shift[i - 1]:+.2e}" if i > 1 else "-"
    )  # 0.01 deg is below the plane resolution
    er = f"{ext_ratio[i - 1]:.5f}" if i else "-"
    ts = f"{tutor_shift[s]:.2e}" if s in tutor_shift else "-"
    tr = f"{tutor_ratio[s]:.4f}" if s in tutor_ratio else "-"
    print(
        f"  {s:>8g}  {xmin[i] - f0:>15.8f}  {shift[i]:>+10.2e}  {es:>11}  {ts:>8}  {wmin[i]:>14.6e}  {ratio[i]:>7.5f}"
        f"  {er:>7}  {tr:>6}"
    )
print(
    "  0.05 deg h -> 0 value carries the 1e-8 µm plane steps of both rows used: about ±3e-8 µm"
)
print(
    f"  sources: table {src[13]}:{lines13[0]}-{lines13[1]}; h -> 0 = 2E(h/16) - E(h/8) from {src[13]}:"
    f"{lines13h[0]}-{lines13h[1]} (derived); tutor typed in"
)
n_pl = find(13, "same quantities at coarser planes") + 2
print(
    f"  0.01 deg shift equals the finest plane spacing (1e-8 µm): resolution limit |shift| <= 2e-8 µm, "
    f"{src[13]}:{n_pl}-{n_pl + 2}"
)
print(
    f"  width law (derived): w = sqrt(w0² + (G s)²), w0 = {w0:.6e} µm, G = {G:.4f} µm/rad "
    f"(per spread {', '.join(f'{g:.4f}' for g in G_each)}); near-axis G = 1/kappa = {1 / kappa:.4f}"
)
print(
    "  tested range s = 0..0.2 deg; spreads where the law reaches each width ratio (interpolated, not simulated): "
    + ", ".join(f"{r:.3g}x at {s:.3f} deg" for r, s in tol.items())
)
print(f"  launch RMS width {w_launch:.6f} µm  {src[13]}:{n_lw}")
print(
    f"  uniform field (k = 0), s = 0.2 deg: width {w_unif[0]:.6f} at launch, {w_unif[1]:.6f} µm at x = f0"
    f"  {src[13]}:{n_unif}"
)
print()
print(
    "checks: Week 9 P(ctrl) - P(hill) = -dp to rounding; noise-off reductions equal Week 8's A = 2 counts; Week 10 row "
    "means equal its printed means; Week 11 entrants = P x 64000 to rounding, paired counts = the smaller "
    "condition's entrants (nested sets); Week 13 angle gain recomputed from the widths to < 1e-4: passed"
)


# %% figure

os.makedirs("figures", exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
ink, gray, grid = "#52514e", "#9c9a92", "#e6e5e0"
blue, orange, aqua = (
    "#257de0",
    "#f47230",
    "#00b894",
)  # categorical slots 1-3, validated all-pairs
chir = {0.0: blue, 0.1: orange, -0.1: aqua}
mk = {0.0: "o", 0.1: "^", -0.1: "v"}
omlab = {0.0: "0", 0.1: "+0.1", -0.1: "−0.1"}
fig, axs = plt.subplots(3, 2, figsize=(12, 15), layout="constrained")

# (a), (b): one column per noise level, chiralities side by side
x9 = {0.0: 0, 0.04: 1, 0.4: 2}
dx = {0.0: -0.2, 0.1: 0.0, -0.1: 0.2}
for ax, key in ((axs[0, 0], "cut"), (axs[0, 1], "dth")):
    for (dr, om), r in w9.items():
        y, e = (-r["dp"], r["se"]) if key == "cut" else (r["dth"], r["dse"])
        ax.errorbar(
            x9[dr] + dx[om],
            y,
            yerr=1.96 * e if dr else None,
            fmt=mk[om],
            color=chir[om],
            ms=8,
            capsize=3,
            lw=1,
            label=rf"$\Omega_0$ = {omlab[om]} rad/s" if dr == 0.4 else None,
        )
    for om in (0.0, 0.1, -0.1):
        ax.plot(
            dx[om],
            w8[om, 1.0][key],
            mk[om],
            mfc="white",
            mec=chir[om],
            mew=1.3,
            ms=8,
            label="Week 8, $A$ = 1 µm/s (launch $r$ = 10 µm)" if om == 0 else None,
        )
    ax.set_xticks(
        [0, 1, 2], ["Noise off", "$D_R$ = 0.04 s$^{-1}$", "$D_R$ = 0.4 s$^{-1}$"]
    )
    ax.set_xlim(-0.6, 2.6)
    ax.grid(True, color=grid, lw=0.8, axis="y")
    ax.set_axisbelow(True)
ax = axs[0, 0]
ax.set_ylim(0, 0.15)
ax.set_ylabel(
    "Reduction in P(enter $r$ < 2 µm), control − hill\n(32 offsets, each weighted 1/32)"
)
ax.text(0, 0.135, "Noise off: one launch = 1/32", ha="center", fontsize=8.5, color=ink)
hs, ls = ax.get_legend_handles_labels()
ax.legend(
    [hs[i] for i in (1, 2, 3, 0)],
    [ls[i] for i in (1, 2, 3, 0)],
    loc="lower left",
    fontsize=8.5,
    frameon=False,
    ncol=2,
)
ax.set_title(
    "(a) Radial hill, Weeks 8–9: fewer entrants into the central disk\n"
    "$A$ = 2 µm/s unless marked; noisy bars ±1.96 SE (64,000 paired launches)"
)
ax = axs[0, 1]
ax.set_ylim(0, 28)
ax.set_ylabel(
    "Mean |Δθ| at exit, hill − matched control (deg)\n(pairs in which both runs exit)"
)
ax.set_title(
    "(b) Radial hill, Weeks 8–9: the outgoing heading cost\n"
    "Same runs and markers as (a); noisy bars ±1.96 SE (≤ 0.3°)"
)

# (c) tilted hill: residence per offset from each side; transmission is complete from both
ax = axs[1, 0]
ax.plot(
    b10, res0, color=gray, lw=1.2, label=r"$\varepsilon$ = 0 (either side)", zorder=1
)
ax.plot(
    b10,
    resL,
    "o-",
    color=blue,
    ms=5,
    lw=1.2,
    label=r"From the left, $\varepsilon$ = +0.75",
)
ax.plot(
    b10,
    resR,
    "^-",
    color=orange,
    ms=5,
    lw=1.2,
    label=r"From the right, $\varepsilon$ = +0.75",
)
ax.text(
    0.03,
    0.97,
    f"Transmitted (far-half exit): left {w10['left']['trans']}, right {w10['right']['trans']}\n"
    f"Mean over all 32 launches: left {w10['left']['res']:.3f} s, right {w10['right']['res']:.3f} s\n"
    + f"Right − left {dres:+.3f} s ($h$ → 0: {dres_ext:+.3f} s)".replace("-", "−"),
    transform=ax.transAxes,
    va="top",
    fontsize=8.5,
    color=ink,
)
ax.set_ylim(0, 6.2)
ax.set_xlabel("Launch offset $b$ (µm)")
ax.set_ylabel("Residence: time with center in $r$ < 6 µm (s)")
ax.legend(loc="lower center", fontsize=8.5, frameon=False)
ax.grid(True, color=grid, lw=0.8)
ax.set_axisbelow(True)
ax.set_title(
    "(c) Tilted hill, Week 10: same transmission, different residence\n"
    "Noise off, straight wiring, deterministic ($h$ = 0.01 s)"
)

# (d) wiring: entry over all launches against escape time over entrants
ax = axs[1, 1]
col11 = {"uniform": ink, "straight": blue, "crossed": orange}
mk11 = {"uniform": "o", "straight": "s", "crossed": "^"}
name11 = {
    "uniform": "Uniform control",
    "straight": "Hill, straight ($C_w$ = +1)",
    "crossed": "Hill, crossed ($C_w$ = −1)",
}
for cond, r in w11.items():
    ax.errorbar(
        r["p"],
        r["tau"],
        xerr=1.96 * r["pse"],
        yerr=1.96 * r["tse"],
        fmt=mk11[cond],
        color=col11[cond],
        ms=9,
        capsize=3,
        lw=1,
    )
    ax.plot(
        r["p_off"],
        r["tau_off"],
        mk11[cond],
        mfc="white",
        mec=col11[cond],
        mew=1.3,
        ms=9,
    )
    ax.annotate(
        name11[cond],
        (r["p"], r["tau"]),
        xytext=(10, -4),
        textcoords="offset points",
        fontsize=8.5,
        color=ink,
    )
ax.plot(
    [],
    [],
    "o",
    color=gray,
    ms=8,
    label="$D_R$ = 0.04 s$^{-1}$, 64,000 launches (±1.96 SE)",
)
ax.plot(
    [], [], "o", mfc="white", mec=gray, mew=1.3, ms=8, label="Noise off, 32 launches"
)
cu, cs = pair["crossed - uniform"], pair["crossed - straight"]
ax.text(
    0.97,
    0.97,
    "Same launches entering under both:\n"
    f"crossed − uniform {cu[3]:+.3f} ± {cu[4]:.3f} s ({cu[0]:,.0f})\n".replace("-", "−")
    + f"crossed − straight {cs[3]:+.3f} ± {cs[4]:.3f} s ({cs[0]:,.0f})",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=8.5,
    color=ink,
)
ax.set_xlim(0, 0.68)
ax.set_ylim(2.3, 4.2)
ax.set_xlabel("P(enter $r$ < 2 µm), fraction of all launches")
ax.set_ylabel(
    "Mean min(τ, 20 s) over entrants (s)\nτ = entry to exit through $r$ = 6 µm"
)
ax.legend(loc="center right", fontsize=8.5, frameon=False)
ax.grid(True, color=grid, lw=0.8)
ax.set_axisbelow(True)
ax.set_title(
    "(d) Wiring on the symmetric hill, Week 11: entry vs escape\n"
    "$A$ = 2 µm/s, $\\Omega_0$ = 0"
)

# (e) lens focal position: shifts against the zero-spread beam, log-log
ax = axs[2, 0]
sd = np.degrees(s_rms)  # launched RMS, deg
ax.axhline(xmin[0] - f0, color=gray, lw=1)
ax.text(
    0.0075,
    (xmin[0] - f0) * 1.6,
    f"Zero-spread beam: $x_{{min}} - f_0$ = {xmin[0] - f0:.4f} µm "
    "(aberration; near-axis prediction 0)",
    fontsize=8.5,
    color=ink,
)
ax.plot(sd[2:], shift[2:], "o", color=blue, ms=8, label="Euler, $h$ = 0.0025 s")
ax.plot(
    sd[2:],
    ext_shift[1:],
    "o",
    mfc="white",
    mec=blue,
    mew=1.3,
    ms=8,
    label="Euler, $h$ → 0 (extrapolated)",
)
ax.plot(
    sd[2],
    tutor_shift[0.05],
    "D",
    mfc="white",
    mec=ink,
    mew=1.3,
    ms=7,
    label="Tutor, independent",
)
ax.plot(
    sd[1],
    2e-8,
    "v",
    color=gray,
    ms=8,
    label="0.01°: below resolution, ≤ 2 × 10$^{-8}$ µm",
)
lead = {"arrowstyle": "-", "color": gray, "lw": 0.7, "shrinkA": 2, "shrinkB": 6}
ax.annotate(
    f"Euler {shift[2] * 1e7:.2f}, $h$ → 0 {ext_shift[1] * 1e7:.1f},\ntutor {tutor_shift[0.05] * 1e7:.2f}"
    " (× 10$^{-7}$ µm)",
    (sd[2], shift[2]),
    xytext=(-150, 22),
    textcoords="offset points",
    fontsize=8.5,
    color=ink,
    arrowprops=lead,
)
ax.annotate(
    f"Euler {shift[3] * 1e6:.2f}, $h$ → 0 {ext_shift[2] * 1e6:.2f}\n(× 10$^{{-6}}$ µm)",
    (sd[3], shift[3]),
    xytext=(-130, 18),
    textcoords="offset points",
    fontsize=8.5,
    color=ink,
    arrowprops=lead,
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.007, 0.3)
ax.set_ylim(1e-9, 0.2)
ax.set_xlabel("Launch-heading RMS spread $s$ (deg)")
ax.set_ylabel("Shift of $x_{min}$ from the zero-spread beam (µm)")
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
ax.grid(True, color=grid, lw=0.8, which="major")
ax.set_axisbelow(True)
ax.set_title(
    f"(e) Parabolic lens, Weeks 12–13: focal position\n"
    f"$|y_0|$ ≤ 1 µm beam, near-axis $f_0$ = {f0:.4f} µm; the focus moves < 10$^{{-5}}$ µm"
)

# (f) lens minimum RMS width: simulated spreads, the width law over the tested range, interpolated tolerances
ax = axs[2, 1]
ss = np.linspace(0, s_rms[-1], 200)
ax.plot(
    np.degrees(ss),
    np.sqrt(1 + (G * ss / w0) ** 2),
    color=blue,
    lw=1.2,
    label=f"√($w_0^2$ + ($Gs$)$^2$), $G$ = {G:.3f} µm/rad (tested range)",
)
ax.plot(
    np.degrees(ss),
    np.sqrt(1 + (ss / (kappa * w0)) ** 2),
    color=ink,
    lw=1,
    ls=(0, (4, 3)),
    label=f"Near-axis estimate, $G$ = 1/κ = {1 / kappa:.3f} µm/rad",
)
ax.plot(sd, ratio, "o", color=blue, ms=8, label="Euler, $h$ = 0.0025 s")
ax.plot(
    sd[1:],
    [tutor_ratio[s] for s in s13[1:]],
    "D",
    mfc="white",
    mec=ink,
    mew=1.3,
    ms=7,
    label="Tutor, independent",
)
for (r, s), lab in zip(tol.items(), ("+10%", "√2", "2×")):
    ax.plot(s, r, "s", mfc="white", mec=gray, mew=1.2, ms=6)
    ax.annotate(
        f"{lab} at {s:.3f}°",
        (s, r),
        xytext=(8, -12),
        textcoords="offset points",
        fontsize=8.5,
        color=ink,
    )
ax.plot(
    [],
    [],
    "s",
    mfc="white",
    mec=gray,
    mew=1.2,
    ms=6,
    label="Interpolated tolerance (not simulated)",
)
ax.set_xlim(-0.005, 0.21)
ax.set_ylim(0.8, 4.8)
ax.set_xlabel("Launch-heading RMS spread $s$ (deg)")
ax.set_ylabel(
    f"Minimum RMS width / zero-spread width\n($w_0$ = {w0 * 1e3:.4f} × 10$^{{-3}}$ µm)"
)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
ax.grid(True, color=grid, lw=0.8)
ax.set_axisbelow(True)
ax.set_title(
    f"(f) Parabolic lens, Weeks 12–13: minimum RMS width\n"
    f"Launch RMS width {w_launch:.4f} µm; the spot grows {ratio[-1]:.2f}× at 0.2°"
)

fig.suptitle(
    "Weeks 8–13: which field, wiring or launch changes move particles, and what each change does to "
    "outgoing heading, escape time and beam width\nIllustrative model parameters; simulations only, "
    "values read from each week's saved output",
    fontsize=11.5,
)
fig.savefig("figures/synthesis.png")
print("saved figures/synthesis.png")
