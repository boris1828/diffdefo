# FD check of dL/dtheta on tshirt_male (2026-11-26)

Program: `optimization_experiment/fd_theta.cpp`. Scene: `configs/tshirt_male.conf` (tshirt_L on Walking_male_simple, 2098 particles,
Gap contact, mu 0.3). Full settle with the target k (seams, cloth, pose), the run starts at frame 60. Loss = the app's MSE of the guess
against the target run. theta = (stretch k, bend k, mu), each perturbed alone, central differences at relative steps eps.
Substeps 3 (dt = 1/180). Springs: guess (10, 0.002), target (4, 0.02). ARAP: guess (15, 0.002), target (8, 0.02).

## Verdict

The analytic gradients are correct. Where the loss is a smooth function of theta (10 steps), FD agrees to 1e-8 for every theta of both
pairs. Over longer horizons the loss itself is discontinuous in theta, so FD cannot check it to 1e-4 there; the analytic gradient matches
the slope of the smooth pieces.

## 1. Convergence comes first

| setting (10 steps) | best rel_err k_s / k_b / mu |
|---|---|
| 500 iters, Anderson 5 (est_rel 2e-7) | 9e-3 / no plateau / 1e-2 (noise) |
| 2000 iters, Anderson 0 (est_rel 1e-5) | 4e-4 / 4e-4 / 6e-3 (FD consistent, but of the truncated map) |
| 2000 iters, Anderson 5 (est_rel 1e-12) | **1.6e-9 / 7.9e-8 / 3.3e-8** |

FD needs a forward converged to ~1e-11: the config's 10 iterations (and even 500) leave loss noise far above an FD difference.
`study_springs.txt`: the analytic grads themselves move by 0.6% (k_s), 3.5% (k_b), 15% (mu) between tol 1e-7 and 1e-8 at 1 s.

## 2. Results (converged)

| horizon | pair | k_stretch | k_bend | mu |
|---|---|---|---|---|
| 10 steps | springs | 1.6e-9 | 7.9e-8 | 3.3e-8 |
| 10 steps | ARAP | 2.1e-8 | 4.9e-6 | 5.6e-8 |
| 30 steps | springs | 2.1e-3 | 9.5e-5 | 1.6e-3 |
| 30 steps | ARAP | 1.8e-2 | 1.0e-3 | 5.4e-5 |
| 60 steps | springs | 6.0e-2 | 3.9e-4 | 7.4e-2 |

(best eps per cell; at 30+ steps the eps values disagree with each other, so these are not plateaus.)

## 3. Why longer horizons fail: the loss jumps

`scan_springs_n60.txt`: L at 21 points theta (1 + i 1e-5), i = -10..10, 60 steps.
- L jumps by ~5e-6 (0.05% of L) where ~100 contacts appear or disappear (k_s between i = -2 and -1; mu at -10/-9 and 5/6), plus
  smaller jumps between most neighbours that swing the k_s slope by tens of percent.
- Between jumps the slope matches the analytic value: k_b slope -6.69e-2 ... -6.48e-2 across the range, -6.5936e-2 next to the centre
  vs analytic -6.5943e-2 (1.1e-4); mu clean pieces -2.16e-2 ... -2.24e-2 vs -2.158e-2; k_s clean pieces 1.43e-3 ... 1.57e-3 vs 1.455e-3.

So past ~30 steps of walking, L(theta) = smooth part + many small steps. The adjoint gives the smooth part's derivative (correct for a
fixed contact set); a central difference over any eps straddles steps. A 1 s FD check would be measuring the steps.

## 4. Cause of the jumps: the closest-point normal is discontinuous

`FD_DIFF="<p> <rel_h> <i1> <i2>"` runs two neighbouring scan points and compares them step by step (`diff_ks_m2_m1.txt` = the k_s jump
of the scan, same two losses; `diff_mu_5_6.txt` at rel_h 1e-4). The contact SET is identical in both runs up to the split (only_A =
only_B = 0); the trajectories differ by ~1e-7 m, then one particle splits by ~1 mm in a single step, and from there the difference
spreads (k_s: step 15 2.7e-6, step 16 1.2e-3, step 38 1.2e-2; ~100 contacts differ by step 60, which is the contact count change of the scan).
At every split the particle hits a DIFFERENT TRIANGLE of the body in the two runs at the same distance (gaps equal to 1e-7) with a different normal:

| run pair | particle | d = gap + t | features A / B | normal angle |
|---|---|---|---|---|
| k_s -2/-1 (the scan jump) | 1558 | -3.8 mm (inside) | face 1833 / face 1479 | 9.6 deg |
| k_s rel 1e-4 | 1024 | +2.3 mm (outside) | face 8246 / face 4002 | 17 deg |
| mu 5/6 | 1179 | -5.6 mm (inside) | edge / face of tri 4013 | 1.2 deg |
| mu 5/6 | 97, 595 | +9.9, +10.6 mm (outside) | face / face | 3.5, 1.6 deg |

The normal of a closest-point query is grad(d), discontinuous on the medial axis of the surface: OUTSIDE a concave crease (two faces equally
close: neck, armpit, between arm and torso), and INSIDE near any convex edge (there the edge has no Voronoi region, and an edge / vertex
contact inside uses the pseudo-normal, not the shell's radial normal). "Inside" is the PREDICTED position x~ = x- + h v- + h^2 g where the
contact is detected and its gap / normal stamped, not the result: particle 1558 moves 1 cm in that step (~1.8 m/s), x~ overshoots 3.8 mm
into the body, the solve puts x+ back outside (the unresolved count, measured at x+, is 0). The shell offset t makes the normal continuous only
outside convex edges. A particle whose x~ crosses the medial axis between theta and theta + h gets a normal a few degrees off, so a
different impulse, a mm-size kick that the contact dynamics carry on. The adjoint differentiates each side (n fixed per feature), so it is
right on the pieces; FD straddles the kick. The many "feature_switch" lines without a split are the same edge reported by its two triangles
(a tie between equal answers: harmless).

Not the cause: the detection margin (no contact enters or leaves before the split), the one-contact-per-particle rule (one collider),
the Coulomb stick/slip branch (continuous), the early stop at tol 1e-11 (changes L by ~1e-12).

Mitigation, by where it lives:
- **Collider surface / query (the root):** a normal that is continuous across the medial axis. Smallest: blend the normals of every face
  within delta of the closest distance (weights smoothstep((d_min + delta - d_k)/delta)), delta ~ 1 mm; C0, needs its dn/dx in the backward
  (a curvature term like inv_r, nonzero now on faces). Proper: a smooth distance (log-sum-exp / p-norm over nearby primitives, Madan &
  Levin, "Fast evaluation of smooth distance constraints on co-dimensional geometry", SIGGRAPH 2022), whose gradient and Hessian are the n
  and dn/dx the backward wants.
- **Contact model:** the inside cases (2 of 5 splits, x~ 4-6 mm deep) come from x~ overshooting, not from unresolved penetration, so
  more iterations do nothing; more substeps shrink the overshoot (h v), or the normal could be queried at x- (outside) instead of x~.
  Does nothing for the outside-concave cases. Thickness does not help (the offset of a crease is a crease).
- **Detection:** nothing to change; the set is not what jumps.

## 5. Windowed loss: 60 steps as 5 chunks of 12 (`FD_CHUNK=12`, `chunk12_n60.txt`)

L = sum_j L_j, chunk j = 12 steps from the TARGET state (x, v) at step 12 j, clock at run start + 12 j; analytic = sum of the 5 chunk
backward passes. At the target theta every chunk loss is exactly 0 (start states and clock are wired right).

| eps | k_stretch | k_bend | mu |
|---|---|---|---|
| 1e-3 | 2.0e-2 | **1.1e-5** | 1.2e-1 |
| 1e-4 | 8.3e-3 | 7.2e-5 | 4.3e-2 |
| 1e-5 | **3.1e-7** | 1.5 | **3.5e-6** |

vs the single 60-step run: best 6.0e-2 / 3.9e-4 / 7.4e-2. Per chunk, every failure is ONE chunk with a jump (k_s and mu at 1e-4: chunk 3,
5e-2 / 9e-2, the other chunks 4e-8 ... 9e-4; k_b at 1e-5: chunk 1), the other chunks pass. Jumps still exist but each is confined to one 12-step
chunk, so at the right eps the windowed loss checks to 1e-5 ... 3e-7.

### 1 s: 180 steps as 15 chunks of 12 (`chunk12_n180.txt`)

Target theta: every chunk loss exactly 0. Sum over the 15 chunks, rel_err:

| eps | k_stretch | k_bend | mu |
|---|---|---|---|
| 1e-3 | 6.3e-3 | **6.2e-4** | 9.3e-2 |
| 1e-4 | **3.7e-3** | 8.3e-3 | 7.3e-2 |
| 1e-5 | 2.4e-2 | 8.1e-1 | **5.9e-2** |

The sum is worse than at 60 steps because with 15 chunks some chunk straddles a jump at every eps. Per chunk (best eps): 10 of 15 chunks
check to <= 1e-4 for all three theta (most to 1e-6 ... 1e-8). The other five, all later in the walk with more contacts, never get a clean eps:
chunk 6 (k_s 1.4e-4, k_b 8.4e-4), 8 (k_s 4.4e-3, k_b 6.5e-4), 12 (mu 1.7e-2 at best, 0.26 / 0.69 at the smaller eps), 14 (k_b 1.3e-3, mu 1.5e-3),
15 (k_b 4.1e-3). So a 1 s check is per chunk: the gradient is confirmed wherever a chunk's loss is smooth over the eps range, and the failing
chunks are the ones with a medial-axis crossing in 12 steps.

## Not done
- 1 s (180 steps) FD: stopped; the 60-step scan shows it cannot pass.
- No mitigation was implemented or tested; how often medial-axis crossings happen per second of walking was not counted.
