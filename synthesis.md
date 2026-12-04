# Weeks 8–13 synthesis (Week 14)
Which changes to the propulsion field or wiring alter where particles go, and what happens to their outgoing motion, escape time or beam width?

**Model and scope.** Every panel uses the same model:
- two transverse nodes, W = 1 µm, node-averaged translation and difference-based turning;
- Euler or Euler–Maruyama stepping;
- illustrative parameters, not measurements;
- deterministic unless a D_R is stated.

Each study uses one field shape, one geometry and one launch grid.

## Results

| Change tested | Where particles go | Outgoing motion, escape or width | Denominator and uncertainty |
|---|---|---|---|
| Radial hill A = 2 µm/s, straight wiring, against a matched uniform control (a, b) | P(enter r < 2 µm) falls by 0.125 (Ω₀ = 0) and 0.094 (Ω₀ = ±0.1 rad/s) with the noise off, by 0.102–0.104 at D_R = 0.04 s⁻¹ and by 0.076–0.080 at 0.4 s⁻¹ | Mean \|Δθ\| at exit 23–24° in every setting | 32 offsets weighted 1/32. Noisy rows: 64,000 paired launches, SE 0.0012–0.0013 (entry), ≤ 0.14° (heading). Noise off: exact, steps of 1/32 |
| Same hill, A = 1 µm/s, noise off (Week 8) | Falls by 0.0625 | 14.4–14.7° | 32 launches |
| Tilted hill ε = +0.75, left vs right launch (c) | Transmitted 32/32 from each side | Residence in r < 6 µm: 2.635 s (left), 2.488 s (right); right − left −0.147 s (−0.148 s as h → 0) | Means over all 32 launches, including 8 that never enter r < 6. Deterministic |
| Crossed vs straight wiring on the hill, D_R = 0.04 s⁻¹ (d) | P(enter): crossed 0.425, uniform 0.254, straight 0.152 | Same-launch escape time: crossed − uniform −0.923 ± 0.003 s, crossed − straight +0.263 ± 0.003 s | Entry: all 64,000 launches. Escape: entrants only (27,209 / 16,276 / 9,744); same-launch differences on 16,276 and 9,744 launches |
| Launch-heading spread 0 → 0.2°, parabolic lens (e, f) | The minimum moves by at most about 5.5 × 10⁻⁶ µm. The zero-spread focus is 0.0220 µm past f₀ | Minimum RMS width × 4.494 (Euler, h = 0.0025 s), × 4.5008 (independent) | 4000 rays, deterministic |

### Notes by panel

**Radial hill, Weeks 8–9 (a, b).**
- **No reduction without deflection.** No tested setting reduced entry without a large outgoing heading change. At half the amplitude (A = 1 µm/s, noise off) both are smaller: the entry reduction is 0.0625 and the deflection 14.4–14.7°.
- **Noise.** Noise erodes the entry reduction but not the heading change. At D_R = 0.4 s⁻¹ the field's own turning |Φ| falls to about 17°; random rotation between the two exits makes up the rest of |Δθ|.
- **Chirality.**
  - With the noise off, Ω₀ = ±0.1 rad/s differs from Ω₀ = 0 by one launch out of 32.
  - With noise, its effect on the entry change is unresolved: chiral minus nonchiral is −0.0015 ± 0.0014 at D_R = 0.04 s⁻¹ and +0.0012 ± 0.0015 at 0.4 s⁻¹.
- **Event resolution.** The entry change moves by at most 0.0009 between h = 0.01 s and h/4.

**Tilted hill, Week 10 (c).**
- **Transmission:** both directions transmit every tested launch, including all 160 on a 0.1 µm grid.
- **Residence:** it differs at every offset that reaches the hill.
- **Reversibility:** with Ω₀ = 0 and no noise, each path can be run backwards. The residence difference therefore comes from sending parallel beams from opposite sides, not from a one-way mechanism.

**Wiring on the symmetric hill, Week 11 (d).**
- **Entry:** crossed wiring turns paths toward the center and raises entry. Its entrants include every uniform-control entrant: it gains 10,933 launches and loses none.
- **Escape depends on the comparison.**
  - Against the uniform control, crossed-wiring entrants leave sooner, because the hill's higher speed carries them out.
  - Against straight wiring on the same hill, they stay slightly longer.
- **Denominators:** entry fractions use all launches. Escape means use each condition's own entrants, so the same-launch differences are the like-for-like comparison.
- **Time limits:** no entrant was still inside at 20 s. The longest stay was 11.66 s (crossed).

**Parabolic lens, Weeks 12–13 (e, f).**
- **Focal position.**
  - The near-axis prediction is that the narrowest point sits at f₀ = 4.0936 µm whatever the heading spread.
  - The simulated beam is narrowest 0.0220 µm farther on (third-order aberration).
  - Heading spread barely moves that point:
    - 0.01°: below the 2 × 10⁻⁸ µm plane resolution.
    - 0.05°: +3.20 × 10⁻⁷ µm (Euler, h = 0.0025 s) and +3.44 × 10⁻⁷ µm (tutor, independent).
    - 0.2°: +4.74 × 10⁻⁶ µm (Euler) and +5.51 × 10⁻⁶ µm (extrapolated to h → 0).
- **Minimum width.**
  - Spread broadens the spot from w₀ = 2.143 × 10⁻³ µm (launch RMS 0.577 µm).
  - Width ratios: 1.0237, 1.4831 and 4.4936 (Euler, h = 0.0025 s) against 1.0238, 1.4844 and 4.5008 (tutor, independent). The independent values equal the h → 0 extrapolation of the script's own time-step refinement (1.0238, 1.4844, 4.5008), so the difference is Euler's first-order error.
  - Over the tested range, 0–0.2°, the widths follow √(w₀² + (Gs)²) with G = 2.692 µm/rad, 3.3% above the near-axis 1/κ = 2.606 µm/rad.
- **Tolerances.** Read off that law, the width grows 10% at 0.021°, √2 at 0.046° and 2× at 0.079°. These are **interpolated, not simulated**.
- **Numerical discrepancy at 0.05°.**
  - Week 13 quoted the 0.05° shift as ±1 × 10⁻⁸ µm. That was only the spread between refinement rows at finite h; it left out the time-step error.
  - At h = 0.0025 s that error is about 2.4 × 10⁻⁸ µm (7%).
  - A scratch Euler run with planes 10⁻⁹ µm apart gives 3.31 and 3.37 × 10⁻⁷ µm at h = 0.000625 and 0.0003125 s. Extrapolated, that is 3.43 × 10⁻⁷ µm.
  - No conclusion changes.

## What the sampled conditions establish

1. **The field moves particles by turning them.** For the radial hill there is a trade-off: fewer disk entrants come with tens of degrees of outgoing deflection, and the trade-off survives noise. This is the opposite of cloak-like behaviour, which would need low entry *and* undisturbed outgoing motion.
2. **Wiring reverses the steering.** The same hill becomes a converging lens with crossed wiring. That changes *where* particles go (more entry), but not *how long* they stay against the uniform control. Inward steering is not retention.
3. **An asymmetric field changed time spent, not destination.** Both directions transmit completely. The residence asymmetry is a property of matched parallel launches in a reversible system.
4. **The lens focuses to an aberration-limited spot.** That spot's position is insensitive to heading spread up to 0.2°, but its width is sensitive: it doubles by about 0.08° (interpolated).
5. **Nothing tested holds particles.** On the radial hill, no noise-off path is held, and the W → 0 ray picture has no circular orbit. The longest noisy stay was 11.7 s.

## What remains open

- **Generality.**
  - One field profile per study, W = 1 µm, illustrative values.
  - Offset-averaged fractions depend on the extent of the launch grid; they are not cross-sections.
  - Mean |Δθ| is measured on the r = 10 µm exit circle.
- **Untested cases.**
  - Noise was not run for the tilted hill or the lens.
  - Chirality was not run in Weeks 10–13.
  - Crossed wiring was run at one noise level only.
  - A chirality effect of a few thousandths in the entry change would not be resolved at the ensemble sizes used.
- **Mechanisms described but not derived:**
  - the first-order residence asymmetry (Week 10);
  - the one-loop crossed-wiring tail (Week 11);
  - the 3.3% excess angle gain and the ≈ 1.8× focal-shift coefficient (Week 13).
- **Not shown:**
  - cloaking;
  - a diode or one-way transport;
  - trapping or capture;
  - a focal length for any real incoming beam.

  The weighted-volume obstruction (`docs/project.md` §13) was not extended to the finite-node model.
- **Topological protection: not tested.** No operator, invariant or boundary-localized state has been defined, and no study looked at edge circulation or its robustness to perturbation. These results neither support nor rule out a topological interpretation; it remains an open hypothesis.
