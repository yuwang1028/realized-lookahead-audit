# Evidence Matrix — draft skeleton (updated 2026-09-12)

## Isaac Sim external validation ★★★ (5 pre-registered operating points, 60 eps × 2 instruments each; Lambda A10, results/isaac_q1_op*.json)

High-fidelity replication with REAL physics (Carter rigid-body dynamics,
torque-driven wheels, PhysX raycast lidar, motor-controller command ramps;
zero training — MPC/reactive as foresight instruments; ramp fidelity
verified empirically at ±4%):

  OP1 low-low            reactive 0.72  mpc 0.82  gain +0.10  (pre-reg <0.10 ✓)
  OP2 commitment@10Hz    reactive 0.82  mpc 0.72  gain −0.10  (pre-reg MISS — honest reversal)
  OP3 evasion 2.0x       reactive 0.28  mpc 0.53  gain +0.25
  OP3b evasion 1.5x      reactive 0.27  mpc 0.47  gain +0.20  (evasion arm ✓)
  OP4 commitment@2Hz     reactive 0.12  mpc 0.92  gain +0.80  (largest anywhere)

**Refined law (stronger than the pre-registered version):** foresight gain
concentrates where the world outruns the decision loop — hazards outrunning
maneuvering authority (evasion arm, +0.20/+0.25), or own momentum outrunning
held decisions (commitment × staleness, +0.80). With fresh decisions AND
known braking physics, brake-aware reactive control suffices even under
commitment (OP2 −0.10): commitment alone is not a foresight niche; commitment
× decision latency is. The staleness collapse hits REACTIVE hardest (0.82 →
0.12; its whole safety is per-step reaction, and a held action at 1.8 m/s
covers 0.9 m blind) while plan-carrying MPC holds (0.92) — sharpening, not
contradicting, the 2D staleness result. Debugging lessons (10 fixes incl.
"planning horizon must cover actuation transients", the actuator-side twin
of Q2's label-horizon law) in isaac/README.md.

Center thesis: **world-model utility in physical agents is not determined by
predictive accuracy alone; it emerges from the relationship between physical
commitment, prediction horizon, feedback availability, and compute
allocation.**

Status labels: ★★★ established (multi-seed / controlled) · ★★ moderate ·
★ directional · ✗ negative result (kept deliberately).

## Isaac learned-WM transfer: FINAL negative, seven rounds (locked 2026-10-10)

Final frozen-test-seed result: 0/100 headline, 0/5 training seeds above
reactive (all exactly 0.000). The post-hoc follow-up (boundary-counterfactual
aggregation + intervention head + learner-visitation exact-action Q)
diagnosed late-binding correctly (critical-state agreement 73%) and lifted
mid-corridor penetration on VALIDATION seeds to 7.2 m, but the gain did NOT
replicate on frozen test seeds (3.4 m) — a held-out-seed optimism the
pre-registered protocol caught. Exact-action Q-greedy HURT control (7.2 -> 4.3 m
on validation), isolating a clean distinction: the boundary head answers
"when must I intervene?" but learned Q does not reliably answer "what exact
action?" Task success remained 0 under every configuration and seed. The
methodological line: risk != info-value != decision-utility, offline (even
counterfactual, even critical-state) != closed-loop, validation != frozen
test. Learned-foresight transfer at matched budgets is the open problem for
the next paper (NEXT_PAPER.md); the CVPR claim rests on the analytic-instrument
validation (Q1 table) and reports the learned transfer as a disclosed failure.

## [superseded] Isaac learned-WM transfer: pre-registered NEGATIVE ✗ (locked 2026-10-08, round 6)

Final quantitative signature: offline expert-state action agreement 70%
vs ON-POLICY agreement 8% (the direct measurement of compounding
distribution shift); iterated DAgger converges measurably but slowly
(8% -> 19% per iteration; penetration 3.1 -> 6.5 m; traces survive the
probe window) and missed the PRE-DECLARED 20% agreement gate — line
closed per commitment. Mechanism: late-binding avoidance — data teaches
P(collision|s,a) near impact while commitment physics demands acting
while still safe-looking; the needed target is future UNRECOVERABILITY.
Costed future work (NEXT_PAPER.md): boundary-counterfactual aggregation
with analytic commitment-envelope labels.

The 2D training recipe (base exploration + expert demos + DAgger + hazard
demos; 3 seeds; ensemble) fails to transfer to Isaac at matched data
budgets: 0.00 success across 480 evaluation episodes over four diagnostic
rounds, each closing a real defect without closing the gap:
(1) risk-floor miscalibration 0.30 -> paralysis (pos_weight must match the
data's accident base rate); (2) recalibration squashed the crash signal
0.98 -> 0.32 -> obliviousness (risk scale and controller constants must be
JOINTLY calibrated); (3) lambda compensation no-op -> counterfactual
wall-blindness found (held-forward risk median 0.048 despite 68% of crash
labels being front-blocked states); (4) scripted hazard demos CLOSED the
counterfactual gap at probe level (median 0.048 -> 0.793) — and closed-loop
stayed 0.00. Round 4 is the strongest form of our own evaluation law:
offline metrics, even counterfactual ones, even after repair, do not
predict closed-loop control. Paper placement: the law holds for analytic
foresight under real physics (instrument validation below); learned
foresight's domain transfer at matched budgets is an OPEN PROBLEM, failure
chain disclosed in full.

## Reviewer-risk pass 2026-10-18 (strong baseline · law statistics · energy)

- **DWA-style instrument** (src/drwm/controller.py DWAController: MPC
  scorer, 1.0 s window, single held primitive, hazard track velocities
  zeroed; scripts/dwa_two_axis.py; results/q1v2_two_axis_dwa.json): on the
  16 two-axis cells (100 eps, same seeds) DWA−Reactive mean −0.013 (positive
  6/16, range −0.14..+0.12); MPC−DWA mean +0.263 (positive 16/16, range
  +0.11..+0.48). → The foresight gain is anticipation of hazard motion, not
  dynamics-aware trajectory evaluation; the reactive baseline is not weak
  in the relevant sense. Isaac DWA cells NOT run (no instance); optional.
- **Law regression** (scripts/law_regression.py; results/law_regression.json):
  64 2D cells; R² 0.335; evasion term +0.123 [+0.065,+0.196] (std β 0.55),
  commitment/latency/interaction terms indeterminate (interaction ΔR²
  0.008); OP4 mispredicted (−0.19 vs +0.80). 2D interval ladders at fixed
  commitment: L1 +0.17/+0.13/+0.24/+0.17, L2 +0.16/+0.18/+0.20/+0.16, L3
  +0.17/+0.16/+0.23/+0.06 at intervals 1/2/5/10 — rises to interval 5,
  falls at 10 (MPC degrades). Paper now states: evasion term quantified;
  commitment×latency rests on designed contrasts; no cross-environment
  dimensionless law claimed. Supp section added with the weak fit.
- **Energy ↔ performance** (jetson_15w.json × hil_b15.json): decision
  compute energy rate K1 0.89 / K2 0.86 / K3 0.85 J/s (f × mJ/decision);
  success per J/s 0.80 / 0.97 / 0.94 → K=2 buys +12 pts at no extra energy.
- **Scope sentence** in §8: results concern the tested recipe, not learned
  WMs in general (TD-MPC2-class methods not evaluated).

## Week-1 learned-WM causal diagnostic — PRE-REGISTERED 2026-10-19 (registered before any cell ran; instance <cloud-instance-ip> provisioned the same day)

Context: user proposes one diagnosis-driven round with stop conditions
(day 7 / 14 / 21 gates). Matrix corrected to OUR architecture: the
WMController already IS "learned per-candidate predictions + a fixed
analytic selector" (V = prog − λr·risk − λu·unc − λc·cost + incumbency, τ
escape); the learned part is only risk/progress/uncertainty per candidate
sequence. Therefore the reviewer's cells C/D (oracle future per candidate)
are exactly analytic nominal-rollout predictions, and E (fixed selector)
is already the deployed design. Diagnostic cells, OP3b, 60 frozen-test
episodes each, identical seeds, no privileged info beyond what is stated:
- **A** learned WM (ckpt/iwm_op3b_bc, intervene-only config) — the
  failure baseline (0.00).
- **B** A + ungated observation (detect_range ∞, no LOS gating; true ids
  and velocities as before) — "is observation the bottleneck?"
- **S** analytic predictions through the WM selector: GeometricScorer
  nominal rollout + constant-velocity hazards → risk/prog per candidate,
  same 49 two-phase sequences, same V rule, same τ escape, no learned net
  — "is the selector or the prediction the bottleneck?"
- **S-frozen** S with hazard velocities zeroed — anticipation vs dynamics
  within the WM selector.
- **F** analytic MPC (reference, 0.48 at OP3b).
Offline companion: the learned ensemble's predicted risk for each of the
686 Phase A (state, primitive) branches vs the TRUE outcome (ranking AUC on
the learner's own states) — "prediction error on own distribution".
Decision gate (day 7): if S ≈ F (within 0.10) → prediction is the
bottleneck → a Week-2 model is justified ONLY as an action-conditioned
counterfactual dynamics model trained on learner-visited states with
true-branch labels (no new heads); if S ≪ F → the WM selector/τ-escape is
defective → fix the selector before any training; if B − A ≥ 0.20 →
observation/state estimation first. Any later training: dev-validation
seeds disjoint from the frozen test (seeds 1e6+ep reserved; never used
for checkpoint selection), one final run, reported regardless.
Success bar if trained: non-zero, multi-seed-repeatable frozen-test
success (≥0.30 target, not expectation); and, under the same selector,
learned prediction > frozen-hazard prediction (else no foresight gain is
realized). Nothing here reopens the CVPR learned line's primary outcome.

**RESULT 2026-10-19 (A10 <cloud-instance-ip>; isaac/diag_week1.py --op 3 =
OPS[3] = OP3b; 60 frozen-test eps/cell, seeds 1e6+ep; file
isaac/results/diag_week1.json). Smoke (cell S, 2 eps) passed first; the
AnalyticPredictorController ran in Isaac without error.**

| cell | success [95% CI] | collision | timeout |
|---|---|---|---|
| A learned WM | 0.000 [0.00,0.00] | 0.57 | 0.43 |
| B A + ungated obs | 0.000 [0.00,0.00] | 0.60 | 0.40 |
| S analytic pred → WM selector | 0.233 [0.13,0.33] | 0.53 | 0.23 |
| Sf S, hazards frozen | 0.217 [0.12,0.33] | 0.45 | 0.33 |
| F analytic MPC | 0.467 [0.33,0.60] | 0.37 | 0.17 |

Gate readings (pre-stated rules applied verbatim):
- B − A = 0.00 < 0.20 → observation/state estimation is NOT the
  bottleneck (full observability does not move the learned WM at all).
- S − F = −0.23, CIs disjoint → **S ≪ F → the WM selector / τ-escape is
  defective**. Given the SAME analytic predictions the MPC uses, the
  V-rule selector reaches half the MPC's success and keeps the collision
  rate at 0.53 (MPC 0.37). Fix the selector before any training.
- S − A = +0.23 → the learned predictions are ALSO deficient: swapping
  them for analytic ones, selector unchanged, recovers the other half of
  the gap. The 0.47 gap splits ~0.23 (prediction) + ~0.23 (selector).
- Sf ≈ S (−0.02) → the selector cannot exploit motion anticipation at
  all; contrast the MPC-frozen ablation (2D), where freezing hazards
  removes the whole +0.24 gain. The anticipation signal is present in S
  and discarded by the selector. This is the sharpest finding.
Day-7 decision: Week 2 = selector repair, no model training. Suspects, in
order: (i) soft risk penalty vs the MPC's HARD clearance / feasibility
rejection (MPC discards infeasible candidates; V only down-weights them);
(ii) τ-escape / intervene_gain firing (A3: 17% intervene) ; (iii) λ
weights tuned for learned-risk scale, not analytic scale. Next
diagnostic: S + hard feasibility gate (reject candidates whose analytic
min clearance < 0.38 m) — if ≈ F, the selector is repaired; then re-run A
through the repaired selector (A′). Training is justified only if A′ ≪ S
after the repair. Dev seeds remain disjoint from 1e6+ep.
Not for the CVPR main paper (frozen); goes to the Paper-2 / learned-WM
follow-up ledger.
**Statistics correction (user, 2026-10-19):** the bootstrap "[0.00,0.00]"
for 0/60 is not a CI for the true success probability; the two-sided
Clopper–Pearson 95% interval for 0/60 is [0, 0.060] (A and B). The S-vs-F
reading above rests on disjoint marginal intervals, not a same-seed paired
test, because diag_week1.py did not save per-episode outcomes; Week-2
saves them and reports paired bootstraps. Week-1 cell F also carried
MPC._last_action across episodes (no reset method); Week-2 resets it.

## Week-2 selector-repair ladder — PRE-REGISTERED 2026-10-19 (before any cell ran)

Design (user's 3×2 matrix, one rung added to split "escape" from
"scoring"): isaac/diag_week2.py, OP3b, **DEV seeds 2e6+ep, 60 episodes
per cell** (disjoint from the frozen test 1e6+ep, which stays untouched
for a single final confirmation). Each selector version runs with
dynamic (constant-velocity) and frozen hazard prediction (suffix d/f):
- **S0** current V rule (Week-1 cell S) — control.
- **S1** + hard feasibility gate only: a candidate is rejected if its
  running-min clearance over the WHOLE predicted trajectory (every step,
  not the end pose; GeometricScorer.min_clearance) is < 0.38 m. If no
  candidate is feasible, the pre-defined fallback is the max-clearance
  candidate (never "stop by default", so collisions are not converted to
  timeouts). λ_risk 4.0, τ escape kept.
- **S1e** S1 + MPC escape/feasibility logic: stationary candidates exempt
  from the gate, no τ escape, all-infeasible fallback = stop (the MPC's).
- **S2** S1e + MPC scoring (λ_risk 3.0). By construction S2 is the MPC
  through the selector code path; **S2 ≈ F is the ladder's internal check**
  (if S2 ≠ F there is an unaccounted difference and the ladder is invalid).
- **Fd** analytic MPC on the same dev seeds (reference; reset per episode).
- **Ap (A′)** the existing learned ensemble (ckpt/iwm_op3b_bc, no
  retraining) through the S2 selector: gate = predicted ensemble risk
  ≥ 0.9 (the risk label ramp equals 1 exactly when clearance ≤ hard, so
  0.9 is the learned analog of the hard constraint; fixed in advance, not
  tuned), pure-stop candidate exempt only at rest (v < 0.05 m/s),
  fallback stop, λ_risk 3.0, λ_unc 0.5, incumbency 0.08, no τ escape, no
  intervene head. Gate-fire and fallback rates are recorded per episode.
Recorded per episode: seed, success, collision, timeout, steps,
fallback_rate, escape_rate, gated_frac. Statistics
(scripts/diag_week2_analyze.py): Clopper–Pearson 95% per cell; same-seed
paired bootstrap (20k) for S1−S0, S1e−S1, S2−S1e, S2−S0, S2−F, d−f within
each version, Ap−S2, Ap−F.
Continue conditions (user's, verbatim in intent):
1. **Selector repair holds** iff S2d − S0d paired CI excludes 0 AND the
   dynamic-minus-frozen difference turns positive under the repaired
   selector (S2d − S2f > 0, ideally S1ed − S1ef > 0 too).
2. **Retraining is justified** iff (1) holds AND Ap − S2d paired CI is
   clearly negative (A′ still far behind the same selector with analytic
   predictions). If S2 ≈ F but Ap ≈ 0 → targeted model training (Week 3).
   If S2 ≪ F → an uncontrolled selector/MPC difference remains → no
   training; find it first.
Where in the ladder the gain appears (S1 vs S1e vs S2) is the diagnosis of
which repair matters. Smoke test (S1d, S2d, Ap × 2 eps) precedes the run.

**RESULT 2026-10-20 (A10 <cloud-instance-ip>, OP3b, dev seeds 2e6+ep, 60 eps
per cell, 10 cells, ~6 h; isaac/results/diag_week2.json; stats via
scripts/diag_week2_analyze.py).**

| cell | success [CP95] | coll | tout | fallback | τ-escape | gated frac |
|---|---|---|---|---|---|---|
| S0d | 0.300 [0.19,0.43] | 0.47 | 0.23 | 0 | 0.09 | 0 |
| S1d | 0.517 [0.38,0.65] | 0.15 | 0.33 | 0.10 | 0.04 | 0.29 |
| S1ed | 0.450 [0.32,0.58] | 0.32 | 0.23 | 0.00 | 0 | 0.24 |
| S2d | 0.450 [0.32,0.58] | 0.33 | 0.22 | 0.00 | 0 | 0.23 |
| Fd | 0.450 [0.32,0.58] | 0.33 | 0.22 | 0 | 0 | 0 |
| Ap | 0.000 [0.00,0.06] | 0.62 | 0.38 | 0 | 0 | 0.09 |
| S0f | 0.333 [0.22,0.47] | 0.32 | 0.35 | 0 | 0.04 | 0 |
| S1f | 0.333 [0.22,0.47] | 0.32 | 0.35 | 0 | 0.04 | 0.20 |
| S1ef | 0.433 [0.31,0.57] | 0.37 | 0.20 | 0 | 0 | 0.19 |
| S2f | 0.317 [0.20,0.45] | 0.45 | 0.23 | 0 | 0 | 0.17 |

Same-seed paired bootstrap (success; wins/losses/ties of 60):
S1d−S0d +0.217 [+0.117,+0.317] 13/0/47; S1ed−S1d −0.067 [−0.200,+0.067]
6/10/44; S2d−S1ed 0.000 [−0.167,+0.167] 13/13/34; S2d−S0d +0.150
[−0.017,+0.317] 18/9/33; **S2d−Fd 0.000, 60/60 identical (ladder check
PASS)**; S0d−S0f −0.033 [−0.200,+0.133]; **S1d−S1f +0.183 [+0.033,+0.333]
18/7/35**; S1ed−S1ef +0.017 [−0.150,+0.183]; S2d−S2f +0.133
[−0.050,+0.317]; **Ap−S2d −0.450 [−0.583,−0.333] 0/27/33**; Ap−Fd same.

Readings against the pre-stated continue conditions:
- **Condition 1 (selector repair) HOLDS for S1, not for S2.** The hard
  whole-trajectory feasibility gate is the only rung that matters:
  +0.22 over the control, 13 wins 0 losses, collisions 0.47→0.15, and the
  dynamic-minus-frozen difference turns positive and significant under it
  (+0.18). Adding the MPC's escape logic (stop fallback, stationary
  exemption, no τ) costs −0.07 (n.s., collisions 0.15→0.32) and λ_risk
  4→3 does nothing. S1f = S0f episode-for-episode: with hazards frozen
  the gate changes no decision, so the gate's whole effect is its
  interaction with motion prediction — the soft V rule was discarding the
  anticipation signal (a 0.2 m-clearance candidate loses 4 points and
  still wins on progress). S2 literal (S2d−S0d) has a CI touching 0.
- **S1 > MPC in direction only** (S1d−Fd = S1d−S2d: +0.067, CI includes
  0). The difference is the all-infeasible fallback: max-clearance
  candidate vs the MPC's stop. Not claimable as significant at n=60;
  worth a confirmatory run only if it becomes a claim.
- **Condition 2 (retraining justified) HOLDS**: A′ = 0/60 through the
  repaired selector, 0 wins 27 losses vs S2d. Note A′'s gated fraction is
  0.09 vs 0.23 for analytic risk on the same selector while its collision
  rate is 0.62: the learned risk head rarely reaches the gate threshold on
  the learner's own states, i.e. the prediction is under-confident /
  miscalibrated exactly where the gate needs it. That is the Week-3
  target (calibrated per-candidate risk on learner-visited states), not a
  new architecture.
- The deployment selector for any Week-3 model is fixed now as S1
  (hard gate on predicted risk ≥ 0.9 analog, fallback = min predicted
  risk candidate, λ_risk 4.0, τ escape kept), chosen on dev seeds;
  frozen test seeds 1e6+ep still untouched.

## Week-3 — PRE-REGISTERED 2026-10-20 (user's Go / Conditional / Gate / Final order)

**Step 1 (Go, offline, no training): candidate-level risk diagnosis on the
686 Phase A true branches.** isaac/diag_week3_offline.py replays each of
the 98 Phase A states (learner-visited; these are on frozen seeds 1e6+ep,
so they may be used for DIAGNOSIS only, never for training or model
selection) and records, for all 48 two-phase candidates, the learned
ensemble risk (5 members, max-over-horizon sigmoid, the quantity the
selector consumes) and the analytic ramp/clearance; the 7 true
per-primitive labels come from Phase A. scripts/diag_week3_offline_analyze.py
computes, with EPISODE-clustered bootstrap (40 clusters; the 48 candidates
of a state are never treated as independent):
primitive-level AUC of best-continuation risk for "truly unrecoverable"
(learned vs analytic ramp vs clearance); gate (≥0.9) recall on
unrecoverable and false-reject on recoverable, learned vs analytic;
calibration bins; the learned risk of the WM's own chosen action at truly
critical states; candidate-level corr(learned, analytic ramp) and
P(learned ≥ gate | analytically infeasible); member disagreement.
Pre-stated reading: a *systematic, learnable* error is one where the
learned AUC is clearly below the analytic AUC AND gate recall on
unrecoverable branches is low (< 0.5) while the analytic gate's is high —
i.e. the head ranks poorly / is under-confident on its own states. If the
learned AUC ≈ analytic AUC and recall is high, the risk head is not the
problem and Step 2 is NOT entered (look at progress/unc terms instead).
**Step 1 RESULT 2026-10-20** (isaac/results/diag_week3_offline.json; 98
states, 686 pairs, 229 truly unrecoverable, 40 episode clusters):

| metric (episode-clustered 95%) | learned ensemble | analytic ramp |
|---|---|---|
| AUC, unrecoverable branches (all 98) | 0.520 [0.47,0.57] | 0.774 [0.70,0.85] |
| gate ≥0.9 recall on unrecoverable | 0.000 [0,0] | 0.410 [0.32,0.51] |
| gate false-reject on recoverable | 0.000 | 0.050 [0.02,0.08] |
| mean risk, unrecoverable / recoverable | 0.151 / 0.077 | — |
| candidate-level corr(learned, ramp), per state | −0.091 [−0.11,−0.07] | — |
| P(learned ≥ gate | analytically infeasible) | 0.029 | — |
| frac candidates flagged (≥gate / ramp=1) | 0.007 | 0.233 |
| WM's own action at 60 truly-critical states | risk 0.03, ≥gate 0/60 | ramp 0.83 |

Calibration: learned risk <0.2 for 598/686 pairs with 30% of those truly
unrecoverable; the few pairs ≥0.6 are 91–100% unrecoverable, i.e. the head
is directionally right where it speaks but almost never speaks.
**Caveat found in the Phase A set**: 79/98 states are at step ≤32 (the
"first divergence" rule) and only 22 distinct analytic clearance vectors
exist among the 98; at those early states the hazards are mostly not yet
observed, so true labels depend on unobserved futures. Split: late states
(step >32, n=19, 133 pairs, 71 unrecoverable) learned AUC 0.734 vs
analytic 0.729, gate recall learned 0.00 vs analytic 0.77, mean learned
risk on unrecoverable 0.41; early states (n=79) learned AUC 0.39 vs
analytic 0.77. Reading: on hazard-visible states the head RANKS as well
as the analytic scorer but its SCALE never reaches the gate (0.41 on
truly unrecoverable branches vs the 0.9 threshold); on early states it
ranks below chance. Both are systematic and learnable (calibration /
distribution shift on learner-visited states), not noise (member std
0.064). Pre-stated criterion met → **Step 2 entered.** Note also that the
risk head is trained on realised collisions under the behaviour policy
(BCE, pos_weight ≤30), not on the ramp the gate assumes; the aux "geo"
head is the one trained with ramp labels on random two-phase sequences.
**Step 2 (Conditional)**: only if Step 1 shows the systematic error —
fix the S1-analog selector, collect learner-visited states by running A′
closed-loop on fresh seeds (never the Phase A/frozen seeds),
label all 48 candidates per state with the analytic ramp (the gate's own
semantics), fine-tune ONLY the existing risk head of each of the 5
members (encoder and other heads frozen), no new heads, no architecture
change. **Step 3 (Gate)**: dev-set closed loop, A″ ≥ 0.30 and A″ dynamic −
frozen paired CI > 0; checkpoint choice on dev only. **Step 4 (Final)**:
one frozen-test run (1e6+ep), reported whatever it shows.

**Step 2 fixed settings (written 2026-10-20 before collection started).**
Checkpoint facts: ckpt/iwm_op3b_bc is variant "state", 5 members, 20
epochs with risk/progress/state/intervene losses; head_geo was NOT trained
(weights at init scale), so no "use the geo head" shortcut exists; the
only ramp-semantics path is fine-tuning head_risk, as the user specified.
- Seeds: collection 3e6+ep (isaac/collect_week3.py, 120 episodes,
  behaviour = old ensemble through the S1-analog selector, held ε=0.15
  random exploration as in every DAgger round); dev gate 2e6+ep (60,
  untouched by training); frozen test 1e6+ep (untouched).
- Labels (scripts/label_ramp.py): for every collected state and every one
  of the 48 two-phase candidates, per-step running-min clearance through
  the ramp hard 0.38 / soft 0.70 (the gate's semantics; the earlier aux
  geo labels used 0.30/0.50).
- Fine-tune (scripts/finetune_risk.py): only parameters named head_risk.*
  train; AdamW lr 3e-4, 8 epochs, batches of 256 states × 8 random
  candidates, BCE on per-step ramp; 10% of COLLECTION episodes held out,
  best-val-BCE epoch kept (the only selection, on collection data).
  Output ckpt/iwm_op3b_w3. The Phase A states are re-scored afterwards
  for diagnosis only (AUC / gate recall before vs after).
- Known precedent (models/wm.py comment): mixing ramp targets into
  head_risk under the SOFT selector once dropped 2D closed-loop success
  0.68→0.22. Under the hard gate the ramp is the intended semantics, so
  this is the test of exactly that; the precedent is recorded, not hidden.
- Step 3 cells (isaac/diag_week2.py, dev seeds, 60 eps): Ap1d/Ap1f with
  the NEW checkpoints (S1-analog selector, dynamic / frozen hazards) and
  Ap1d with the OLD checkpoints as the control that separates the
  selector change from the fine-tune. Pass iff new Ap1d ≥ 0.30 AND new
  Ap1d − Ap1f paired CI > 0. Also reported: new − old Ap1d.

**Step 2 RESULT 2026-10-20.** Collection: 120 episodes, 17,757 states,
outcome 120/120 collision (0 success, 0 timeout; ~148 steps/episode) —
the learner's own distribution is almost entirely pre-collision states.
Labels: 31.7% of (state, candidate) pairs analytically infeasible.
Fine-tune (head_risk only, 8 epochs fixed): val BCE 0.92–1.00 → 0.42–0.44
for all 5 members, still decreasing at epoch 8 (the pre-stated budget was
kept; no extension). Phase A re-score (diagnosis only; before → after):

| member | AUC all | gate recall all | false-reject | AUC late | gate recall late |
|---|---|---|---|---|---|
| before (ensemble mean) | 0.520 | 0.00 | 0.00 | 0.734 | 0.00 |
| s0 | 0.632 | 0.04 | 0.00 | 0.775 | 0.14 |
| s1 | 0.623 | 0.08 | 0.01 | 0.762 | 0.27 |
| s2 | 0.626 | 0.04 | 0.00 | 0.754 | 0.14 |
| s3 | 0.634 | 0.11 | 0.00 | 0.799 | 0.37 |
| s4 | 0.608 | 0.06 | 0.00 | 0.767 | 0.20 |

Ranking improved (0.52 → ~0.63; late 0.73 → ~0.77) and the gate now
fires on 14–37% of truly unrecoverable late branches (from 0) with no
false rejects, but recall stays well below the analytic 0.77 — the scale
problem is reduced, not solved, within the fixed budget. Step 3 is run
regardless (pre-registered order).

**Step 3 RESULT 2026-10-20 — GATE FAILED.** Dev seeds 2e6+ep, 60 eps
(isaac/results/diag_week3_gate_new.json / _old.json):

| cell | success [CP95] | coll | tout | τ-escape | gated frac | steps |
|---|---|---|---|---|---|---|
| new ckpt, S1-analog, dynamic (Ap1d) | 0.000 [0,0.060] | 0.78 | 0.22 | 0.067 | 0.03 | 506 |
| new ckpt, S1-analog, frozen (Ap1f) | 0.000 [0,0.060] | 0.63 | 0.37 | 0.052 | 0.03 | 570 |
| old ckpt, S1-analog, dynamic (control) | 0.000 [0,0.060] | 0.62 | 0.38 | 0.001 | 0.09 | 549 |
| old ckpt, S2-analog (Week-2 Ap) | 0.000 [0,0.060] | 0.62 | 0.38 | 0 | 0.09 | 555 |
| analytic S1d / S1f (Week-2) | 0.517 / 0.333 | 0.15 / 0.32 | | | 0.29 / 0.20 | |

Paired: new Ap1d − Ap1f 0.000 (0/0); new − old Ap1d 0.000; new Ap1d −
S1d −0.517 [−0.650,−0.383], 0 wins 31 losses. Pass criteria (≥0.30 and
dynamic > frozen) both fail; **Step 4 (frozen test) is NOT run.** Note the
fine-tuned head made closed-loop behaviour WORSE on collisions (0.62 →
0.78) and its gate fired on only 3% of candidates at the states it
visited (old head 9%; analytic 29%), although offline on the Phase A
states its recall had risen — a post-hoc threshold diagnostic follows.

**Post-hoc threshold diagnostic (2026-10-20, held-out 10% of COLLECTION
episodes, 2,071 states × 48 candidates, 30.7% analytically infeasible;
not used for any decision):**

| gate | old recall / false-reject / flagged | new recall / false-reject / flagged |
|---|---|---|
| 0.5 | 0.50 / 0.08 / 0.23 | 0.84 / 0.23 / 0.46 |
| 0.6 | 0.41 / 0.04 / 0.17 | 0.75 / 0.12 / 0.35 |
| 0.7 | 0.32 / 0.01 / 0.12 | 0.64 / 0.04 / 0.26 |
| 0.8 | 0.24 / 0.00 / 0.08 | 0.51 / 0.01 / 0.18 |
| 0.9 | 0.14 / 0.00 / 0.05 | 0.35 / 0.00 / 0.12 |

Mean prediction on infeasible pairs 0.51 → 0.75 (median 0.50 → 0.81); on
feasible pairs 0.20 → 0.35. The fine-tune moved the scale as intended but
an under-trained head hedges below the 0.9 threshold on most infeasible
candidates (10th percentile 0.43), and raised the risk of feasible
candidates too (soft V penalty λ=4 then suppresses progress; τ-escape
rate 0.001 → 0.067 in closed loop, collisions 0.62 → 0.78). Contrast
with closed-loop gated_frac 0.03: that average is dominated by open-space
decisions; the decisive states are the few steps where a hazard enters the
funnel, and there the Phase A late recall (0.14–0.37) says the gate
mostly still does not fire. Reading: ramp calibration of head_risk is
learnable (held-out BCE still falling at the fixed budget) but one 8-epoch
round on 120 collision-only episodes does not reach gate-grade
confidence; the pre-registered round is over and reported as a FAIL.
Any further round is a NEW pre-registration (candidates: gate 0.7 with
a longer fixed budget and a collection mix that includes MPC-driven
successful episodes so feasible candidates are not up-weighted; or
replacing the soft λ·risk term by the gate alone so calibration of the
feasible range stops mattering). Frozen test seeds remain untouched.

## Rebuttal program (reviewer confounds) — PRE-REGISTERED 2026-10-21, before any run

Two facts checked in code first:
- F1. The reactive instrument's stopping margin ALREADY includes the
  decision hold: baselines.ReactiveController uses d_stop = v²/(2a⁻) +
  v·react_time and run_validation sets react_time = 0.15 + replan_interval
  × 0.1 s (0.65 s at OP4's 2 Hz); the 2D two-axis sweep sets react_time =
  0.15 + delay·0.1. The "+0.80 at 2 Hz" was measured against a hold-aware
  reactive controller. Experiment A makes this explicit instead of
  asserting it.
- F2. The K×f ensemble HAS a data confound: L3_wm_state_s0/s1/s2 are
  stage "dagger2" members whose data = shared base (800 eps) + each seed's
  OWN two DAgger rounds (3 variants × 150 eps × 2 = 900 eps). K=1 saw 1,700
  episodes; K=2 saw 2,600 distinct episodes. Experiment B is required; it
  cannot be reconstructed from the old histories (intermediate checkpoints
  gone), so it is a fresh self-contained design.

**A — hold-aware reactive baselines at OP2 and OP4 (Isaac).** Same seeds
1e6+ep, n=100 per cell, MPC rerun on the same seeds. Reactive variants:
(i) naive: react_time 0.15 s regardless of hold (what the reviewer fears
we did); (ii) hold-aware: 0.15 + hold (the deployed baseline);
(iii) hold-aware + conservative width: robot_radius 0.45→0.60;
(iv) DWA-style with the hold: DWAController (1 s window, single held
primitive, hazards frozen, MPC's scorer and feasibility) replanning at
the OP's interval; (v) VO (below) at the OP's interval. Reported: success,
collision, timeout, paired MPC-minus-variant with bootstrap CI.
Pre-stated: at OP4 the gain over (ii) and (iii) stays ≥ +0.50; (i) is
worse than (ii) (so hold-awareness matters and was present); if the gain
over (iii) or (iv) falls below +0.30 the OP4 claim is re-stated as a
baseline-dependent effect.

**B — data-matched ensemble ablation (2D, L3).** Three independent
histories H_A/H_B/H_C: base collection seeds 11/12/13 (800 eps,
reactive+held-ε as in full_pipeline), two DAgger rounds each with the
state controller (450 eps per round, ε 0.20, matching the old per-round
volume), state variant, 20 epochs, members M_A/M_B/M_C. Single-union
models U_AB, U_AC, U_BC, U_ABC trained on the union of the final
aggregates (base counted once) at (a) equal epochs (20) and (b) equal
gradient steps (steps matched to one member). Evaluation on L3, seeds
1e6+ep, n=300, decide time logged: every M at K=1@10 Hz and 5 Hz; every
pair at K=2@5 Hz; ABC at K=3@3.3 Hz; every U at K=1@10 Hz and 5 Hz.
Pre-stated: diversity has an independent contribution iff K=2 pairs at
5 Hz beat the matching U at 10 Hz (paired CI > 0) under both (a) and (b);
if U at 10 Hz ≥ the pair, the +12 pp is a data-volume effect and the
Q3/abstract claim is re-stated accordingly.

**C — velocity-obstacle baseline (2D two-axis + Isaac OP2/OP4).**
VOController: same 7 primitives, same nominal ramp rollout over a 1 s
window and the same static-clearance feasibility as the DWA instrument;
in addition a primitive is infeasible if its mean velocity over the
window lies inside any tracked hazard's velocity obstacle (constant
velocity from the tracker, combined radius + margin, truncated at 2.5 s);
chooses the feasible primitive with the largest progress minus action
cost; STOP when none is feasible. Run on the 16 two-axis cells (100 eps,
same seeds) and at Isaac OP2/OP4 (n=100). Pre-stated: VO's gain pattern
over the reactive instrument has the same sign structure as MPC's on the
two-axis grid (positive where MPC is, within the double-deficit corner
collapse) — the mechanism is not MPC-specific; MPC − VO is reported, not
predicted.

**D — observability 2×2 (Isaac OP3b, 87/120/180°).** {VFH, VFH+look} ×
{MPC, MPC+look}, governor OFF, n=60, same seeds, visibility logging.
Look = the same rotate-to-look rule (ten consecutive stops → rotate toward
the goal-side unobserved sector) applied to either controller. Reported:
MPC − VFH at equal sensing policy, and look − no-look for each controller.
Pre-stated: at 180° MPC+look − VFH+look stays > 0; at 87° both look
variants stay ≤ 0.05.

**E — allocation across regimes (2D, existing L3 members).** K×f grid at
C≈10 {(1,1),(2,2),(3,3)} and C≈5 {(1,2),(2,4),(3,6)} under three physics:
L3 default; high-commitment (brake 0.6, actuation_delay 3); high-evasion
(agent_speed_scale 1.5); n=200, seeds 1e6+ep. Reported with paired CIs.
No prediction beyond "the optimum may move"; a regime-dependent optimum
is reported as such.

**F — number audit** of the four inconsistencies named by the review
(0.81 vs 0.27, 0.73 vs 0.713, +0.13 vs +0.18, −0.10 vs −0.13) after A–E.

Compute plan: Isaac queue on the A10 after the FOV rerun: A (≈12 h), D
(≈6 h); 2D jobs (B, C-2D, E) run concurrently on the A10 CPU/GPU, niced.

### RESULTS 2026-10-21 (A10 <cloud-instance-ip>; files in results/)

**A — hold-aware reactive baselines (Isaac, n=100, seeds 1e6+ep; MPC
from the same run; results/isaac_q1_op{4,1}_A_*.json).**

| OP | MPC | VFH hold (deployed) | VFH naive | VFH hold+0.60 | DWA | VO |
|---|---|---|---|---|---|---|
| OP4 2 Hz | 0.85 [0.76,0.91] | 0.08 (MPC−: +0.77 [+0.68,+0.85]) | 0.50 (+0.35 [+0.24,+0.46]) | 0.00 (+0.85) | 0.47 (+0.38 [+0.26,+0.49]) | 0.41 (+0.44 [+0.33,+0.55]) |
| OP2 10 Hz | 0.70 [0.60,0.79] | 0.75 (−0.05 [−0.18,+0.08]) | 0.69 (+0.01) | 0.00 (+0.70) | 0.64 (+0.06 [−0.05,+0.17]) | 0.55 (+0.15 [+0.04,+0.26]) |

Readings: (1) The deployed baseline IS hold-aware (F1) — and the
pre-stated prediction "naive worse than hold-aware" FAILED in the other
direction: at OP4 the hold-inflated stop distance makes VFH stop and
rotate inside the crossing hazards' path (collision 0.92 vs 0.50 for the
naive margin). Hold-awareness is not a missing ingredient; it is a
liability for a stop-based reactive rule in traffic. (2) Against the
strongest reactive-family instruments (naive VFH 0.50, DWA 0.47, VO 0.41)
the OP4 gain is +0.35..+0.44 with CIs above +0.24 — the pre-stated bar
(≥ +0.30 over DWA / hold+width) is met, but the headline "+0.80" must be
restated as "+0.77 vs the hold-aware VFH; +0.35 to +0.44 vs naive VFH,
DWA and VO". (3) hold+0.60 m width is degenerate in this corridor (1.00
collision at both OPs): excluded from claims, reported. (4) OP2 at 10 Hz:
no gain over any VFH/DWA (−0.05..+0.06), +0.15 over VO — the
"commitment alone is not a niche" reading stands. Calibration note: the
fast-OP empirical a_brake (54 m/s²) is the known crash-into-scenery
artefact; controllers use the configured 0.8 m/s² as always.

**B — data-matched ensemble ablation (2D L3, 300 eps/cell, seeds
1e6+ep, paired; results/exp_b_ensemble.json). THE PRE-REGISTERED
CONDITION FAILS.** Three independent histories (base seeds 11/12/13, 800
eps + 2 DAgger rounds of 450), members M_A/M_B/M_C; unions trained on the
merged aggregates at equal epochs and at equal gradient steps.

| cell | succ | | cell | succ |
|---|---|---|---|---|
| M_A/M_B/M_C @10 Hz | 0.523 / 0.563 / 0.597 | | K2_AB/AC/BC @5 Hz | 0.517 / 0.587 / 0.633 |
| K3_ABC @3.3 Hz | 0.573 | | U_AB eqepoch/eqsteps @10 Hz | 0.807 / 0.733 |
| U_AC eqepoch/eqsteps @10 Hz | 0.663 / 0.607 | | U_BC eqepoch/eqsteps @10 Hz | 0.770 / 0.747 |
| U_ABC eqepoch/eqsteps @10 Hz | 0.623 / 0.750 | | | |

Paired contrasts: K2 − its own members at K=1@10 Hz is −0.007, −0.047
(AB), +0.063, −0.010 (AC), +0.070, +0.037 (BC) — the ensemble does not
reliably beat its best member at full rate. **Union at 10 Hz − pair at
5 Hz is positive in all 6 comparisons: +0.290 [+0.217,+0.363] and +0.217
[+0.150,+0.283] (AB), +0.077 [+0.013,+0.140] and +0.020 [−0.047,+0.083]
(AC), +0.137 [+0.077,+0.197] and +0.113 [+0.047,+0.180] (BC)**; for K=3,
U_ABC eqsteps − K3 = +0.177 [+0.117,+0.237]. Pre-stated reading applies:
*the +12 pp is a data-volume/coverage effect, not an independent
contribution of ensemble diversity.* At equal training data and equal
deployment compute, one model at full replan rate dominates the ensemble
at reduced rate, under both training-budget controls.
Caveats recorded: (i) this pipeline's members are weaker in absolute
terms than the paper's original L3 members (0.52–0.60 vs 0.73 at
K1@10 Hz) because each history's DAgger used one controller variant
rather than three — the internal comparison is matched, the absolute
level is not; (ii) the ensemble's uncertainty penalty (λ_unc 0.5) acts on
member disagreement, so ensembling weak, disagreeing members can be
actively worse than either; (iii) the HIL measurement itself is
unaffected — it compares a FIXED model set at different (K,f), which
remains a valid deployment statement.
Paper consequence: the Q3 claim is restated as a statement about
allocating inference compute over a *given* model set, with the
data-matched control reported; the causal "diversity beats freshness"
wording is removed from abstract, intro, §6 and Fig. 1.

## Label horizon × rollout horizon 2×2 — FOLLOW-UP, PRE-REGISTERED 2026-10-21 before running (existing checkpoints, no training)

Confound: scripts/q2_horizon_scan.py ties the label window, the training
rollout length and the deployment rollout length to one H. The horizon
dip could therefore be a label effect, a planning-truncation effect, or
both. Design (2D, EnvConfig(accel=1.0, brake=b), replan interval 1,
evaluation seeds 1e6+ep, n=200, identical across cells; decide_ms
logged): deploy each existing H-trained checkpoint at rollout R ∈
{10, 15}: cells (L10,R10), (L10,R15), (L15,R10), (L15,R15). Primary:
brake 1.2 with the three training seeds that exist (s0, s1, s2),
reported per seed and as the 3-seed mean. Secondary: brake 0.6, seed 0.
Note that the off-diagonal cells deploy a model at a rollout length it
was not trained at; the GRU rolls out to any length, and this is the
same mismatch a practitioner would face, but it is a limitation of using
existing checkpoints and is stated.
Pre-stated readings (on the 3-seed mean, paired by evaluation seed):
- If (L10,R15) ≈ (L15,R15) and ≫ (L10,R10): the dip is planning
  truncation → the paper's label-ambiguity explanation is withdrawn and
  the section says rollout horizon.
- If (L10,R15) ≈ (L10,R10) ≪ (L15,R10) ≈ (L15,R15): the dip is the label
  horizon → label explanation stands (with the "indistinguishable to the
  model" wording).
- Both effects or neither clean → report the 2×2 as such and keep only
  "non-monotone horizon sensitivity".
"≈" means the paired difference's 95% interval includes 0; "≪" means it
excludes 0. Nothing else is tuned; one run.

**RESULT 2026-10-21 (local CPU; results/horizon_2x2.json, log
results/horizon_2x2.log). Brake 1.2, three training seeds, 200 paired
evaluation episodes each (600 pooled):**

| seed | L10,R10 | L10,R15 | L15,R10 | L15,R15 | decide ms R10 / R15 |
|---|---|---|---|---|---|
| s0 | 0.440 | 0.520 | 0.585 | 0.655 | 1.5–1.6 / 2.2–2.4 |
| s1 | 0.400 | 0.315 | 0.435 | 0.410 | 1.6–1.7 / 2.4–2.5 |
| s2 | 0.320 | 0.310 | 0.485 | 0.610 | 1.7 / 2.4–2.5 |
| pooled | 0.387 | 0.382 | 0.502 | 0.558 | |

Paired contrasts (pooled, seed-paired): rollout effect at label 10
−0.005 [−0.040, +0.030] (incl 0); rollout effect at label 15 +0.057
[+0.018, +0.095]; label effect at rollout 10 +0.115 [+0.073, +0.158];
label effect at rollout 15 +0.177 [+0.133, +0.220]. **Pre-stated
reading 2 applies with one qualification: the label horizon is the
primary cause** — a model labelled at H=10 is NOT recovered by giving it
a 15-step rollout (−0.005), while lengthening the labels helps at either
rollout (+0.12, +0.18) in all three seeds (s1 weakest: +0.035 / +0.095).
A secondary rollout effect (+0.06) exists only once the labels are long
enough; the two interact rather than add. The label-ambiguity
explanation therefore stands as the main driver (wording corrected to
"states indistinguishable to the model"), and the paper reports the
rollout contribution alongside it.
Secondary, brake 0.6 (seed 0; H_commit ≈ 17, so both 10 and 15 are
"short"): label effect at rollout 10 is −0.090 [−0.155, −0.025], at
rollout 15 +0.025 [−0.025, +0.075]; rollout effect at label 15 +0.095
[+0.035, +0.155]. The label effect is configuration-specific — it does
not generalise to the slower-braking family — consistent with the
earlier failed dip-shift and with keeping "a design rule for this
family, not a scaling law".
Cost split, from the logged decide times: deployment latency depends on
R only (R10 1.5–1.7 ms, R15 2.2–2.5 ms, identical across L), so the label
horizon is a training-time cost. Success–latency frontier at brake 1.2:
(L15,R10) 0.502 at 1.64 ms beats (L10,R15) 0.382 at 2.23 ms — longer
labels buy more than longer rollouts, at lower deployment cost.
Isaac planning-horizon 15→25 claim: no paired measurement exists in the
ledger; the sentence is softened in the paper to a development note and
claims nothing quantitative until measured.

## Commitment × decision-latency factorial — FOLLOW-UP, PRE-REGISTERED 2026-10-21 before running

**Status: a NEW experiment designed after the held-out analysis exposed a
design flaw (64 of 76 cells at τ_decide=0.1 s, so d·τ ≡ 0.1·d and the
interaction is collinear with the commitment main effect). It is
reported as a follow-up validation, never as the original
pre-registration.**

How d_commit was manipulated in the existing cells (checked in code):
brake deceleration × actuation delay at fixed robot speed v=1.0
(twoaxis16, layout12), plus speed in joint36; obstacle distance never.
Commitment (brake/delay) and latency (replan interval) are independent
knobs in the environment, so they can be crossed.

Question: does commitment moderate the effect of decision latency on
the foresight gain?
Design (2D, DynamicNavEnv, hazard speed scale 1.0, mixed layouts, v=1.0;
scripts/factorial_dtau.py):
- Commitment levels, the twoaxis ladder so results link to existing
  cells: (brake, delay) = (2.4,0) d=0.21 m; (1.2,0) 0.42; (1.2,3) 0.72;
  (0.6,3) 1.13.
- Decision interval τ_decide ∈ {1,2,5,10} steps = {0.1,0.2,0.5,1.0} s
  (0.05 s is below the 0.1 s control period and not realisable).
- Controllers at every cell, same seeds 1e6+ep, n=200: MPC (horizon 15);
  VFH hold-aware (react_time 0.15 + τ_decide, the deployed baseline);
  VFH hold-blind (0.15 s); VO. Both instruments are queried on the same
  steps (run_episodes applies replan_interval uniformly); decide_ms is
  logged separately from the hold.
Analysis, fixed in advance:
1. Per cell Δ_F(d,τ) = success(MPC) − success(baseline), paired per seed,
   for each of the three baselines.
2. Primary: difference-in-differences I = [Δ(d_H,τ_H) − Δ(d_H,τ_L)] −
   [Δ(d_L,τ_H) − Δ(d_L,τ_L)] with d_L = 0.21, d_H = 1.13, τ_L = 0.1 s,
   τ_H = 0.5 s (not 1.0 s, pre-stated: at 1.0 s both controllers may
   fail and the gain may close — the pre-registration says the response
   need not be monotone). Seed-level paired bootstrap (each seed
   contributes all four cells) → 95% interval. Reported for each
   baseline.
3. Secondary: on the 16 cell means, OLS additive (d + τ) vs interaction
   (d + τ + d·τ); interaction coefficient with a seed-bootstrap interval;
   and the full 4×4 gain surface with per-cell paired intervals.
4. Robustness: I at τ_H = 0.2 s and 1.0 s, reported regardless.
Pre-stated readings: interaction present iff I > 0 with the interval
excluding 0 against the deployed (hold-aware) baseline AND the sign of I
agrees for the hold-blind baseline; if I's interval includes 0 for the
deployed baseline, the paper says the moderation was not detected in a
crossed design and keeps the regime-boundary wording. Either way the
result does not reinstate Eq. 1 as a predictive law; a positive I shows
moderation in the tested range, not the product form.

**RESULT 2026-10-21 (local CPU, 16 cells × 4 controllers × 200 paired
episodes; results/factorial_dtau.json; scripts/factorial_dtau_analyze.py).
PRIMARY TEST FAILS; a secondary, baseline-specific moderation appears.**

Gain surfaces (MPC − baseline, paired mean; rows d_commit 0.21/0.42/0.72/
1.13, columns τ 0.1/0.2/0.5/1.0 s):
- vs VFH hold-aware (deployed): +0.12/+0.12/+0.15/+0.15; +0.16/+0.12/
  +0.17/+0.13; +0.18/+0.18/+0.21/+0.16; +0.19/+0.17/+0.17/+0.15. Flat in
  τ at every commitment level; both controllers degrade together (MPC
  0.95→0.61, VFH 0.77→0.46 at d=1.13 from τ=0.1 to 1.0).
  **I(τ_H=0.5) = −0.055 [−0.155, +0.040] — includes 0 (PRIMARY).**
  τ_H=0.2: −0.020 [−0.095,+0.055]; τ_H=1.0: −0.070 [−0.175,+0.035].
  OLS d·τ coefficient −0.070 [−0.208, +0.068]; R² additive 0.32 → 0.43.
- vs VFH hold-blind: same picture; I(0.5) = −0.030 [−0.125, +0.065].
- vs VO: +0.01/+0.03/+0.04/+0.05; 0.00/+0.01/+0.04/+0.03; +0.01/+0.02/
  +0.10/+0.17; **+0.07/+0.05/+0.18/+0.27 [+0.18,+0.34]**. The gap opens
  with BOTH d and τ. I(0.5) = +0.090 [−0.010, +0.190] (includes 0, just);
  I(1.0) = +0.165 [+0.045, +0.280] (excludes 0); OLS d·τ coefficient
  +0.257 [+0.109, +0.401], R² additive 0.72 → 0.91 with the interaction.

Pre-stated reading applied: **moderation of latency's effect by
commitment is NOT detected against the deployed reactive baseline** (nor
the hold-blind one). The paper keeps the regime-boundary wording and
says so. Secondary (not the primary comparison, reported as such): the
moderation IS present against the velocity-obstacle instrument, strongly
at the longest hold. Interpretation offered, not proven: VO anticipates
hazard motion over a 1 s window but not the robot's own held commitment,
so where hold × stopping distance exceeds its window it fails and the
MPC's longer rollout still covers it — commitment × latency moderates
the value of a rollout long enough to cover the hold, not the value of
anticipation versus none. This matches the Isaac audit direction (MPC −
VO +0.15 at OP2/10 Hz → +0.44 at OP4/2 Hz, same physics).
Cross-environment inconsistency recorded: in Isaac the reactive baseline
collapses under the 2 Hz hold (+0.77 gain) while in the 2D factorial it
degrades at the same rate as the MPC (gain flat). The Isaac behaviour is
at least partly the hold-inflated-margin failure identified in audit A
(VFH halts inside crossing traffic, collision 0.92); the 2D hazards at
×1.0 do not punish that the same way. This is reported, not resolved.
Noted for honesty: the d·τ surface against VO shows the threshold-like
rise (+0.01 → +0.10 → +0.17 at d=0.72; +0.07 → +0.18 → +0.27 at 1.13)
that a "remaining margin < 0" mechanism would produce; the present data
cannot distinguish product from threshold forms.

## Held-out foresight-value prediction — PRE-REGISTERED 2026-10-21, before running (no new simulation; existing cells only)

Question the AC raises: does the characterization PREDICT the gain on
configurations it was not fitted to, and is the product form better than
additive or single-variable forms? Everything below is fixed now;
scripts/heldout_prediction.py implements exactly this and is run once.

Data (gain = success(MPC) − success(reactive), one row per CONFIGURATION,
never per episode): joint36 (36 cells, v varies, τ=0.1 s), twoaxis16 (16
cells, hazard ratio × d_commit, τ=0.1 s), L1/L2/L3 replan ladders (12
cells, fixed physics per layer, τ ∈ {0.1,0.2,0.5,1.0} s), layout12 (12
cells, 4 configurations × 3 geometry families, τ=0.1 s). Isaac's 5
operating points are held out entirely as an external test.
Features: ev = max(0, v_hazard/v_robot − 1); d = d_commit = v·τ_act +
v²/2a⁻; τ = τ_decide; geometry = corridor / blind_corner / warehouse /
mixed (the 2D default draws per episode, coded "mixed").

Models, fixed in advance, all ordinary least squares:
  M0 intercept only (predict the training mean)
  M1 ev only
  M2 d only
  M3 ev + d + τ (additive)
  M4 ev + d + τ + d·τ (interaction — the paper's Eq. 1 form)
  M5 M4 + geometry dummies (reported for the layout subset only)
Validation: leave-one-GROUP-out, groups = {joint36, twoaxis16, L1sweep,
L2sweep, L3sweep, layout12}; out-of-fold predictions pooled once, then
R², MAE and sign accuracy computed on the pooled out-of-fold vector.
Secondary: leave-one-CELL-out within the pooled 2D data. External: fit on
all 2D, predict the 5 Isaac OPs.
Acceptance (stated before seeing results): M4 must beat M3 AND M1 on
pooled out-of-fold MAE and sign accuracy, in the grouped scheme, to keep
calling the product form supported. Otherwise Eq. 1 is downgraded in the
paper to a conceptual hypothesis organising designed contrasts, with the
displayed relation relabelled and the abstract's "characterization"
claim narrowed accordingly. No formula search: these five models only,
one run, reported whatever it shows.
Known design weakness to report regardless: τ varies only inside the
three ladders and d_commit takes two values there, while the 52
joint36+twoaxis16 cells all sit at τ=0.1 s — so d·τ is weakly
identified by construction, and a grouped CV will expose that.

**RESULT 2026-10-21 (scripts/heldout_prediction.py, one run, 76
configurations: joint36 36, twoaxis16 16, L1/L2/L3 ladders 4 each,
layout12 12). THE ACCEPTANCE CRITERION FAILS.**

Leave-one-group-out, pooled out-of-fold (R² / MAE / sign accuracy):
intercept only −0.040 / 0.075 / 0.97; evasion only +0.002 / 0.070 /
0.97; commitment only −0.053 / 0.075 / 0.97; additive +0.027 / 0.069 /
0.97; **interaction +0.023 / 0.070 / 0.97**; +geometry +0.056 / 0.070 /
0.97. Paired bootstrap on out-of-fold absolute errors: MAE(M4)−MAE(M1)
−0.0000 [−0.0039, +0.0039], MAE(M4)−MAE(M3) +0.0007 [−0.0003, +0.0023]
— **no difference**. Leave-one-cell-out agrees (interaction −0.023,
worse than evasion-only +0.005); only the geometry model gains there
(+0.230), and that fold shares configurations across geometries, so it
is not a clean out-of-sample statement.
External test, fit on all 2D and predict the 5 Isaac OPs: additive MAE
0.206, sign 0.80; **interaction MAE 0.285, sign 0.60 — the worst model**,
predicting OP4 at −0.19 against +0.80 observed. No model predicts either
designed contrast (OP2 −0.10, OP4 +0.80); all sit near the training mean
+0.21.
Two honest qualifications of what this does and does not show:
- Sign accuracy is uninformative here: 74 of 76 cells have a positive
  gain, so "always predict positive" scores 0.97. We report it but do
  not use it.
- A noise ceiling bounds any model: gain SD across cells is 0.097 while
  the per-cell sampling SE of a success difference at n=100–200 is about
  0.066, so roughly 47% of the between-cell variance is measurement
  noise and the maximum attainable R² is about 0.53. The models reach
  ≈0.03. The failure is therefore not only noise.
- Structural weakness, as pre-stated: τ_decide varies only inside the
  three ladders (12 of 76 cells) and d_commit takes two values there,
  while the other 64 cells sit at τ=0.1 s, so d·τ is weakly identified
  by design. This is a property of the experiment grid, not of the data
  analysis, and it is why the product form rests on designed contrasts
  rather than on a fit.
**Consequence applied to the paper (per the pre-registration):** Eq. 1 is
relabelled a conceptual hypothesis organising designed contrasts, not a
validated predictive rule; the abstract and intro drop any claim that the
characterization predicts the gain; §4 states the held-out failure
explicitly; the supplement carries the full table. The designed-contrast
evidence (OP2 vs OP4 at identical physics; the frozen-hazard and VO
ablations; the layout breakdown) is unaffected — it never relied on the
regression.

**Reviewer-driven wording corrections applied 2026-10-21 (no new runs).**
(1) OP2 is baseline-dependent, not flat: MPC−VFH(hold) −0.05
[−0.18,+0.08], MPC−DWA +0.06, but MPC−VO +0.15 [+0.04,+0.26]; §4 now
says so. (2) The FOV mechanism is stated as an association: observation
recency and success move together, strata are per-controller, staleness
is not isolated from what else widening the sector changes — "consistent
with a belief-freshness explanation", never "demonstrates". (3) No 120°
threshold is claimed: the plain gain is non-monotone (87° 0.00, 105°
+0.10, 120° −0.05, 135° +0.12, 150° +0.13, 180° +0.13) with overlapping
intervals, so the main text reads a wide-versus-narrow difference only.
(4) The OP4 audit is labelled a separate rerun that reproduces the
pre-registered +0.80 as +0.77 at n=100; +0.35..+0.44 is the comparison
against stronger baselines, never merged with the pre-registered number.
(5) Union-vs-pair is "all six point estimates favour the union, five of
six intervals exclude zero" (AC eq-steps +0.020 [−0.047,+0.083]).
(6) The supplement's apparatus figure caption now says the 87° frame is
one instant, not evidence of non-detection, pointing to the visibility
table. (7) §7 states explicitly that the whole visibility-aware effect is
rotate-to-look, an active-perception intervention changing where the
robot points, not added predictive capability.

**C — velocity-obstacle instrument (2D 16 cells, 100 eps, paired;
results/vo_two_axis.json).** VO − reactive is positive in 16/16 cells
(mean +0.22; CIs exclude 0 in all 16), sign-agrees with MPC − reactive
16/16, correlation 0.92 across cells. MPC − VO: mean +0.03, positive in
11/16, CI excludes 0 in 2/16 (0.72/×1.5 +0.09; 1.13/×2.0 +0.10). Decide
time: reactive 0.33 ms, DWA 3.7, VO 4.5, MPC 30.8 ms (loaded box,
relative). Reading: the two-axis gain pattern is reproduced by a classic
1 s velocity-obstacle controller — the mechanism is anticipating hazard
motion, not MPC's multi-step rollout, which adds ~+0.03 on this grid
(consistent with the frozen-hazard ablation). The paper's "predictive
instrument" claim is therefore about hazard-motion anticipation; MPC's
extra over VO is small except in the two deepest cells. In Isaac (A
above) MPC − VO is +0.44 at OP4 and +0.15 at OP2 — larger than in 2D,
where the VO's 1 s window undercovers the 2 Hz hold.

**E — allocation across regimes (2D, existing data-diverse L3 members,
n=200, seeds 1e6+ep; results/exp_e_regimes.json).**

| regime | C≈10: K1@10 / K2@5 / K3@3.3 | K2−K1 | K3−K1 | C≈5: K1@5 / K2@2.5 / K3@1.7 | K2−K1 | K3−K1 |
|---|---|---|---|---|---|---|
| L3 | 0.72 / 0.82 / 0.80 | +0.10 [+0.04,+0.15] | +0.07 [+0.01,+0.14] | 0.65 / 0.73 / 0.65 | +0.09 [+0.02,+0.15] | +0.01 [−0.07,+0.08] |
| high-commitment | 0.48 / 0.63 / 0.58 | +0.14 [+0.07,+0.21] | +0.10 [+0.04,+0.17] | 0.42 / 0.55 / 0.46 | +0.12 [+0.05,+0.20] | +0.03 [−0.04,+0.10] |
| high-evasion | 0.50 / 0.56 / 0.49 | +0.07 [+0.01,+0.12] | −0.01 [−0.07,+0.06] | 0.45 / 0.51 / 0.47 | +0.06 [−0.01,+0.12] | +0.03 [−0.05,+0.10] |

Reading: a second data-diverse member at half the rate beats one member
at full rate in all three regimes at C≈10 (CIs > 0) and in two of three
at C≈5; the third member at a third of the rate loses its advantage under
evasion and at the low budget. The optimum is regime-dependent in
magnitude (largest under high commitment, smallest under high evasion),
not in sign for K=2. Members are still the data-confounded ones; B
decides attribution.

**Q2 FOV rerun (n=60, seeds 1e6+ep; results/isaac_q1_op3_fov2_*.json;
scripts/analyze_fov2.py).** Plain MPC − reactive: 87° 0.00; 105° +0.10
[0.00,+0.22]; 120° −0.05 [−0.18,+0.08]; 135° +0.12 [−0.03,+0.27]; 150°
+0.13 [−0.03,+0.30]; 180° +0.13 [−0.02,+0.28]. With rotate-to-look
(= "aware"; governor-only is IDENTICAL to plain at 120° and 180°,
episode for episode, so the entire aware effect is the observation
rule): 87° +0.03; 105° +0.27 [+0.15,+0.38]; 120° +0.13 [0.00,+0.27]; 135°
+0.15; 150° +0.15; 180° +0.25 [+0.10,+0.40]. Rotate-only − plain (MPC):
120° +0.18 [+0.03,+0.33], 180° +0.12 [0.00,+0.23]. **n=60 supersedes the
n=40 numbers**: the 180° plain gain is +0.13 (was +0.23 at n=40; same
first 40 seeds), aware +0.25 (was +0.38). Observability logging:
pre-commitment detection of the critical hazard is 0.98–1.00 at EVERY
angle (first detection at 5.7–6.2 m) — the hazard is NOT "never seen";
at narrow angles it is seen early, then leaves the sector before the
decisive moment: MPC's critical hazard is "previously seen, not visible
at t_c" in 77–85% of episodes at ≤120° and 63–75% at ≥135°; success in
the visible stratum 0.60–0.72 vs 0.24–0.45 in the previously-seen
stratum at ≥120°. Pre-stated prediction "pre-commitment detection rate
rises with angle, <0.2 at 87°" FAILED — detection is early everywhere;
what the angle changes is whether the hazard is still in view when the
decision is made. The never-seen stratum is empty (≤2%). Rule latency:
both rules O(1); decide times are dominated by machine load (10–25 ms
MPC) and are not comparable across cells.

**D — observability 2×2 (OP3b, governor off, n=60, same seeds;
results/isaac_q1_op3_D_*.json). COMPLETE.**

| FOV | sensing | VFH | MPC | MPC − VFH (paired) |
|---|---|---|---|---|
| 87° | no look | 0.00 | 0.00 | +0.00 |
| 87° | look | 0.00 | 0.03 | +0.03 [0.00,+0.08] |
| 120° | no look | 0.17 | 0.12 | −0.05 [−0.18,+0.08] |
| 120° | look | 0.17 | 0.30 | +0.13 [−0.02,+0.28] |
| 180° | no look | 0.27 | 0.40 | +0.13 [−0.02,+0.28] |
| 180° | look | 0.27 | 0.52 | **+0.25 [+0.10,+0.40]** |

look − no-look for VFH is exactly 0.00 at all three angles (identical
episodes): the VFH instrument never emits ten consecutive STOPs, because
its own blocked-state behaviour is already to rotate in place toward the
goal side (baselines.ReactiveController), so the wrapper never fires —
the reactive instrument HAS the equivalent look-around behaviour by
construction, and the earlier MPC-only application was therefore not an
unfair advantage. For MPC, look − no-look is +0.03 / +0.18
[+0.03,+0.32] / +0.12 [0.00,+0.23] at 87/120/180°. Pre-stated readings
both hold: at 180° MPC+look − VFH+look = +0.25 > 0; at 87° both look
variants ≤ 0.05. Conclusion for the paper: at equal sensing policy the
foresight gain is still present above the boundary and absent below it,
and active looking helps only the controller that can stall (MPC), which
is itself a fact about the predictive instrument, not about information.

## Q2 observability analysis (FOV rerun) — PRE-REGISTERED 2026-10-21 (protocol fixed before any run; needs an Isaac instance)

Purpose: turn the FOV sweep from a sensor ablation into an observability
analysis (reviewer P0 items). Implementation fact that defines
observability: on both sensor paths the controller consumes DETECTIONS,
not pixels/beams — a mover is a detection iff within detect_range, in
line of sight, and inside ±FOV/2 (bridge._observe); detections go through
DetectionAssociator (ids, finite-difference velocity, 4 s timeout) and
ObstacleTracker (constant-velocity belief). Protocol:
- Angles 87/105/120/135/150/180 (60, 360 reuse existing n=40 cells);
  n=60 per cell; seeds 1e6+ep; OP3b; est_vel on.
- Conditions: plain; aware (governor+rotate); at 120 and 180 also
  governor-only and rotate-only. Reactive rerun under governor for the
  governor conditions (expected unchanged, as before).
- Logging (run_validation.py --log-visibility): per step per mover —
  ground-truth distance, detected flag; per decision — controller
  decide time (ms). Per episode derived: t* (collision step, else argmin
  distance), h* (nearest mover at t*), L = ceil((0.25 + v_max/a_brake)/dt)
  = 5 steps at OP3b, t_c = t* − L; stratum of h* at t_c ∈ {visible,
  previously seen, never seen}; first-detection step and distance of h*;
  pre-commitment detection = h* detected at or before t_c.
- Pre-stated: MPC's pre-commitment detection rate rises monotonically
  with FOV, < 0.2 at 87°, > 0.6 at 180°; MPC success in the never-seen
  stratum ≤ reactive's; the gain concentrates in the visible stratum.
  Per-stratum gains are descriptive (strata assigned per controller).
  Rule latency expected < 0.1 ms per decision (both rules are O(1)).
- Budget: 28 runs × 60 eps ≈ 14 h single-stream on an A10, ~8 h with two
  streams. Script: isaac/run_fov2.sh.
Main-text wording corrected 2026-10-21 from the raw logs: the gain is
0.00 at 120° (both 0.17) and +0.23 at 180°; zero crossing is in
(120°,180°], not below 120°. The 2D dual-mode sensing paragraph moved
from the main text to the supplement (section "Buying observation").

## Week-3 Round 2 — PRE-REGISTERED 2026-10-20 (written before any new collection, training or cell)

Two directions from the Round-1 failure, tested together as a factor
matrix on the SAME dev seeds (2e6+ep, 60 eps/cell) so they can be
compared in paired form. All settings below are fixed now.
- **Direction A (calibration)**: gate threshold 0.7 (from the post-hoc
  table: new-head recall 0.64 / false-reject 0.04 on held-out collection
  states; chosen BEFORE any closed-loop use), a longer fixed fine-tune
  budget (30 epochs, same lr 3e-4, same batch, head_risk only, best
  val-BCE epoch on the 10% collection hold-out), and a collection mix:
  the existing 120 learner episodes (3e6+ep, all collisions) PLUS 120
  MPC-driven episodes on fresh seeds 4e6+ep with the same held ε=0.15
  exploration, states subsampled every 3rd step (MPC episodes are ~5×
  longer) so successful, feasible-rich states are represented. Labels
  unchanged (ramp 0.38/0.70, all 48 candidates). Output ckpt/iwm_op3b_w3b.
- **Direction B (selector)**: "gate-only" selector — hard gate on
  predicted risk, NO soft λ·risk term (V = prog − λc·cost + incumbency
  among feasible candidates), fallback = min-risk candidate, τ escape
  kept (it cannot fire on risk any more; kept for parity). Analytic
  version G (same rule with analytic ramp, gate = ramp ≥ 0.9 ⇔ clearance
  below hard + 0.03 m) is run as the reference check.
Cells (dev seeds; d = dynamic, f = frozen hazards):
  G-d, G-f           analytic, gate-only selector (direction-B reference)
  B1-d, B1-f         new ckpt w3b, gate 0.7, S1 soft selector (direction A alone)
  B2-d, B2-f         new ckpt w3b, gate 0.7, gate-only selector (A + B)
  B3-d               OLD ckpt bc, gate 0.7, gate-only selector (B alone, control)
  B4-d               new ckpt w3b, gate 0.9, S1 soft (threshold effect alone)
Pre-stated readings:
- Direction B is viable for the reference iff G-d is within 0.10 of S1d
  (0.517) in paired terms and G-d − G-f > 0; if G-d collapses, the gate
  alone cannot carry the analytic instrument and B is dropped for the
  learned model too.
- A learned configuration PASSES iff success ≥ 0.30 (CP95 lower bound
  > 0.10) AND its d − f paired CI excludes 0. Four learned dynamic cells
  are tested (B1, B2, B3, B4); this is stated as 4 comparisons and the
  bar is not relaxed for it. The frozen test (Step 4) is run ONCE, for
  the single passing configuration with the highest dev success, and
  reported whatever it shows. If none passes, no frozen run; the learned
  line stops here for this paper cycle.
- Attribution: B2 − B1 isolates the selector change at equal head;
  B2 − B3 isolates the fine-tune at equal selector; B1 − B4 the threshold.
Statistics: Clopper–Pearson per cell; same-seed paired bootstrap (20k)
for every contrast named above.
**Deviation logged 2026-10-20, before any training on the data:** the MPC
collection with held ε=0.15 produced 10/10 collisions at ~83 steps per
episode (the MPC alone collides 0.33 at ~800 steps), i.e. the robot was
under random control about half the time and no successful episode was
being collected — the stated purpose of this collection. The collection
was stopped at 10 episodes, discarded, and restarted with ε=0.05 (the
Isaac DAgger default in collect_isaac.py), everything else unchanged.
This changes the data mix only; no gate, threshold, selector or training
setting was touched, and no closed-loop result informed the change.

**Round 2 RESULTS (2026-10-20/21; isaac/results/r2_*.json).**
Collection (ε=0.05, MPC, seeds 4e6+ep, stride 3): 120 eps, 47 success /
73 collision, 15,138 states. Fine-tune on 17,757 + 15,138 states, 30
epochs: val BCE 0.405–0.415 (Round 1 at 8 epochs: 0.42–0.44). Phase A
re-score: AUC 0.56–0.65, late recall 0.10–0.21 (Round 1: 0.61–0.63 /
0.14–0.37) — the longer budget and success-rich mix did not improve the
diagnostic; the late-state gate recall got slightly worse.
Dev cells (60 eps, 2e6+ep):

| cell | success | coll | tout | fallback | τ-esc | gated |
|---|---|---|---|---|---|---|
| G-d analytic gate-only, dynamic | 0.000 | 0.63 | 0.37 | 0.383 | 0 | 0.59 |
| G-f analytic gate-only, frozen | 0.000 | 0.30 | 0.70 | 0.310 | 0 | 0.53 |
| B1-d new ckpt w3b, gate 0.7, S1 soft | 0.000 | 0.72 | 0.28 | 0.005 | 0.076 | 0.19 |
| B1-f same, frozen | 0.000 | 0.72 | 0.28 | 0.004 | 0.084 | 0.19 |

- **Direction B is dead at the reference**: removing the soft λ·risk
  term collapses the analytic instrument from 0.517 (S1d) to 0.000. With
  no margin term the robot chooses the maximum-progress feasible
  candidate, skirts obstacles at the 0.38 m boundary, and the gate then
  rejects 59% of candidates with a fallback at 38% of decisions
  (collision 0.63, or, frozen, timeout 0.70). The hard gate works only
  TOGETHER with the soft margin; "gate alone" is not a viable selector.
  Per the pre-stated reading, B is dropped for the learned model; B2/B3
  are reported for completeness when they finish.
- **Direction A fails the gate**: B1-d 0/60 (CP95 upper 0.060) with
  collisions 0.72; dynamic = frozen episode-for-episode.

Remaining cells (complete 2026-10-21):

| cell | success | coll | tout | fallback | τ-esc | gated |
|---|---|---|---|---|---|---|
| B2-d new ckpt, gate 0.7, gate-only | 0.000 | 0.72 | 0.28 | 0.096 | 0 | 0.51 |
| B2-f same, frozen | 0.000 | 0.68 | 0.32 | 0.073 | 0 | 0.48 |
| B3-d OLD ckpt, gate 0.7, gate-only | 0.000 | 1.00 | 0.00 | 0.000 | 0 | 0.26 |
| B4-d new ckpt, gate 0.9, S1 soft | 0.000 | 0.72 | 0.28 | 0.000 | 0.081 | 0.05 |

**ROUND 2 VERDICT: no learned configuration passes (all 0/60, CP95 upper
0.060); Step 4 (frozen test) is NOT run; the learned closed-loop line is
closed for this paper cycle.** Attribution reads: B2 − B1 = 0 (selector
change at equal head: nothing); B2 − B3 = 0 on success but collisions
1.00 → 0.72 (the fine-tune changes behaviour but never to success); B1 −
B4 = 0 (threshold 0.7 vs 0.9: nothing). The frozen test seeds 1e6+ep were
never used for selection or training at any point in Weeks 1–3.
What the three weeks established, in order: (Week 2) a hard
whole-trajectory feasibility gate plus the soft margin term is the
selector that lets accurate per-candidate predictions realise the
foresight gain (+0.22 over the deployed rule, dynamic − frozen +0.18);
(Week 3, Step 1) the deployed risk head is directionally right but
under-confident on the learner's own states (gate recall 0 at 0.9); (Step
2–3, two rounds) ramp-calibrating that head on 33k learner- and
MPC-visited states moves its scale (held-out recall 0.35–0.64 at 0.9/0.7)
yet never produces a single closed-loop success, and the diagnostic late-
state recall never exceeds 0.37; (Round 2, G cells) the gate cannot
replace the margin term even for the analytic reference. The gap is
therefore not the selector and not the threshold; it is the prediction
quality of this model family at the decisive few states, and closing it
is a modelling problem outside the fixed-budget fine-tuning tried here.
This stays out of the CVPR main paper (frozen); it is Paper-2 material.

## Final pre-submission checks 2026-10-19 (user's reviewer plan; no new training)

- **MPC-frozen ablation** (controller.py FrozenHazardMPC: identical
  horizon 15 / two-phase candidates / scorer / feasibility as MPC, hazard
  velocities zeroed; scripts/frozen_two_axis.py; results/q1v2_two_axis_frozen.json):
  closes the confound that DWA also changed horizon and candidate
  structure. Pre-stated reading: MPC − frozen isolates anticipation;
  frozen − DWA isolates horizon/candidates. **RESULT (16 cells, 100 eps):
  MPC−frozen +0.239, positive 16/16, range +0.13..+0.44; frozen−DWA
  +0.023 (11/16); frozen−reactive +0.010 (9/16).** Freezing hazards alone,
  with identical horizon/candidates/scorer, removes the whole gain → the
  gain is anticipation; horizon/candidate structure contributes ~0.02.
  Written into §4 and the supp table caption.
- **Layout sensitivity** (scripts/layout_sensitivity.py;
  results/layout_sensitivity.json): the 2D env draws a layout per episode
  from {corridor, blind_corner, warehouse} (EnvConfig.layout="random"
  default) — so every 2D sweep already mixes three families; this run
  breaks the gain down per layout at 4 representative cells (low-low,
  high-commitment, high-evasion, both), reactive vs MPC, 100 eps. Reading
  rule: the claim is the SIGN and ordering of the gain per layout, not the
  magnitude.
- **Layout sensitivity RESULT**: corridor +0.06/+0.11/−0.05/0.00;
  blind_corner +0.17/+0.17/+0.53/+0.51; warehouse +0.09/+0.25/+0.19/+0.11
  (low-low / high-commitment / high-evasion / both). Sign holds 10/12; the
  two exceptions are the straight corridor's evasion cells (reactive
  dodges fast hazards in open geometry, 0.91). §4: evasion deficit = fast
  hazards in constraining/occluding geometry, not speed alone; commitment
  term positive in all three families.
- **Claim–evidence audit**: abstract "compact empirical law" → "compact
  qualitative law"; §4 displayed relation changed from "gain ∝ …" to
  "gain = F(…), F increasing up to the ceiling — qualitative, not fitted";
  §3 states layouts-per-episode and that v_maneuver is a proxy (speed
  cap); supp adds a definitions section (measured vs configured vs proxy);
  §Jetson energy sentence states its basis (15 W mJ/decision × hold-set
  rates, mode-independent); learned-WM scope sentence present in §8;
  headline numbers grep-consistent across main and supp (16/16, 0.89/0.86/
  0.85, +0.80, 600+, 0.713/0.833/0.803, +0.120, 82.9, +0.26).

## Phase A — Last-recoverable-state counterfactual test (TRUE branch rollouts by replay) — PRE-REGISTERED 2026-10-16, before any run

Gap it closes: the seven learned-WM rounds used an ANALYTIC recoverability
label (commitment envelope, collect_boundary.py) because Isaac envs cannot be
snapshotted. Whether that label agrees with true Isaac physics was never
checked. Method (isaac/replay_branch.py): (0) determinism check — replay 10
recorded prefixes, final pose within 2 cm of the record, else abort and
report; (1) run the frozen learned WM (ckpt/iwm_op3b_bc, intervene-only
config, OP3b, frozen test seeds 1e6+ep) with MPC shadowed at every step,
record divergence states (WM≠MPC); WM config = the final intervene-only
evaluation's (intervene_gain=3.0, q_gain=0, λ_risk=4.0, λ_unc=0.5,
incumbency 0.08, horizon 25); select the FIRST divergence state per
episode that precedes a collision/timeout plus up to 2 later ones with
analytic intervene=1 (target 100-150 states); (2) for each state and each
primitive a∈{0..6}: reset same seed, replay the executed prefix, hold a for
REC_H=20 steps, continue with nominal MPC to episode end; true_recoverable(s,a)
= no collision within 100 steps after the branch; (3) compare with
analytic recoverable(s,a), the WM's action, MPC's action, intervene-head
output. Predictions: **A1** analytic vs true label agreement ≥ 90% over
(s,a) pairs → label valid; < 70% → the rounds trained on an invalid "when"
signal. **A2** at states with ≥1 truly recoverable action, the WM's chosen
action is truly unrecoverable in ≥ 50% of cases and MPC's is recoverable in
≥ 80% → wrong action at the last recoverable moment. **A3** the intervene
head fires (p > 0.5) at ≥ 70% of states where WM's action is unrecoverable
but an alternative is recoverable → "when" known, "how" wrong. Outcome
rules: A1 fail → §8 mechanism rewritten to "invalid recoverability label",
a correctable cause; A1 ∧ A2 pass → when≠how confirmed with true rollouts;
A2 fail → failure is compounding shift after the decision, not at it;
determinism fail → test not run, reported as infeasible. No model is
retrained; nothing feeds back into the CVPR learned line (stays closed).
Cost deviation logged 2026-10-16 before any branch ran: the first
collection computed analytic labels at EVERY divergence (timeout episodes
have >1000) and ran the WM on CPU — 6 episodes in 3 h. Restarted with the
WM on GPU, analytic labels at every 8th divergence during collection
(labels for selected states are computed at branch time from the replayed
state, so A1 is unaffected), and 40 episodes instead of 60 (≈120 states
still). Selection rule unchanged otherwise.
Determinism check 2026-10-16: 10 replayed prefixes (90-1200 steps,
collisions and timeouts) reproduce the recorded final pose with worst
error 0.0 cm → Isaac open-loop replay is bit-deterministic here; Phase A
feasible as designed. 40-episode collection complete (WM on GPU); branch
phase launched (98 states selected from 26 collision + 14 timeout
episodes; 0 successes).
Collection-phase observations (before any branch result): the frozen WM
disagrees with shadow-MPC at a median 81% of steps; first divergence at
median step 23. At divergence states the WM's action is STOP in 95%
(19,150 of ~20,000) while MPC's is ROTATE-LEFT (16,296) / rotate-right /
forward-left — the learner freezes where the expert turns. The intervene
head is SILENT on the learner's own distribution: mean p=0.01, p>0.5 at
only 1% of divergence states — so the 73% critical-state agreement
(measured on the expert's distribution) does not transfer to the states
the learner actually visits. A3 is therefore expected to FAIL; the
mechanism is sharper than "when ≠ how": on its own trajectory the learner
does not even know WHEN. 10 REOBSERVE (a=7) emissions mapped to stop.
**PHASE A FINAL 2026-10-16 (98 states × 7 primitives = 686 true-branch
rollouts; results/phaseA_branches.json):**
- **A1 = 0.829 → INTERMEDIATE** (pre-set thresholds were ≥0.90 valid /
  <0.70 invalid; neither). Direction: the analytic commitment-envelope
  label is OPTIMISTIC — 94 pairs "recoverable" but truly not (13.7%) vs
  23 the other way (3.4%). Per primitive (analytic vs true recoverable
  rate): forward 0.02/0.02, forward-left 0.96/0.80, forward-right
  0.87/0.58, slow 0.88/0.78, stop 0.89/0.84, rotate-L 0.89/0.82, rotate-R
  0.89/0.84 → the label over-credits TURNING maneuvers by 16-29 points.
  A correctable cause for the next attempt (train on true-branch labels).
- **A2 PASS**: all 98 states still had ≥1 truly recoverable action;
  MPC's chosen action recoverable 0.83 (pred ≥0.80), WM's unrecoverable
  0.61 (pred ≥0.50) — the learner picks a doomed action at the last
  recoverable moment in 61% of divergence states.
- **A3 FAIL**: at the 60 truly-critical states (WM's action doomed, an
  alternative recoverable) the intervene head fires at 0.17 (pred ≥0.70).
  The "when" learned on the expert's distribution (73%) does not transfer
  to the learner's own states.
Reading for §8: three quantified mechanism facts replace the inferred
one — (i) wrong action at the last recoverable moment (61% vs expert 17%);
(ii) the intervention signal is silent on the learner's distribution
(17%); (iii) the recoverability label itself was 83% faithful and
optimistic about turns. Stopping is truly recoverable 84% of the time
here (movers swerve around a stopped robot), which is why the learner's
freeze mostly ends in timeouts, and forward is almost never recoverable
at a divergence (0.02). Learned line stays CLOSED; this is diagnosis.

## Experiment 3 — Field-of-view dose-response with observability-aware instruments — PRE-REGISTERED 2026-10-16, before any run (post-hoc follow-up to the depth negative; labelled as such)

Design: FOV as a pure observability variable on the lidar pipeline
(scan outside ±FOV/2 → max range; detections gated by bearing within FOV +
LOS + range; velocity estimated), FOV ∈ {60, 87, 120, 180, 360}°, with the
real 87° depth camera as the anchor. Instruments: plain MPC / plain Reactive
(unchanged Q1 instruments) and observability-aware variants defined ONCE
here: (Rule A, both) sensor-horizon governor — commanded speed capped so
that stopping distance v·τ + v²/2a ≤ 0.6 × min forward free range within
±30°; (Rule B, MPC only) rotate-to-look escape — after ≥ 10 consecutive STOP
decisions with the goal unreached, choose the rotation toward the
goal-side unobserved sector (REOBSERVE realized physically by a forward
sensor). OP3b primary (crossing hazards), 40 eps/cell, seeds 1e6+ep;
20 cells = 5 FOV × {MPC, MPC-aware, Rea, Rea-aware}; plus replan interval
5 at FOV 87° and 360° (8 cells). Predictions: **V1** plain-MPC success is
monotone non-decreasing in FOV and the gain (MPC−Rea) crosses zero between
87° and 180° — a minimum field of view below which foresight does not pay.
**V2** at 87°, aware-MPC recovers ≥ 50% of the 360° gain and times out
< 20%. **V3** the zero-crossing FOV is larger at replan interval 5 than
at 1. **V4** emulation validity: lidar-mask 87° and real depth 87° agree
within 0.10 for both plain controllers (else the curve is reported as an
emulation with that caveat). Outcome rules: V2 fail → "explicit
information gathering, as instrumented, does not recover the niche"; V1
fail → no dose-response, reported; V3 fail → latency does not interact
with observability, reported. Plain-instrument cells use the unchanged
pre-registered instruments; aware cells are a new instrument and are
never compared against the Q1 table.
Pre-chain trace 2026-10-16 (2 eps each, FOV 87, aware): governor capped
speed on 19-117 steps/episode and rotate-to-look triggered — both rules
engage. All four traced episodes still ended in collision at x≈8-8.5 with
movers entering from outside the FOV: the governor keys on FORWARD free
range and cannot address lateral blind-side entry. Logged as an
observation; instruments unchanged; chain launched as pre-registered
(V2 may well fail — that is the result then).
Mechanism hypothesis written 2026-10-16 BEFORE any chain cell finished:
the collisions are lateral blind-side entries at the funnel x≈8-9.5 (box
face near the centreline; robot and ping-ponging movers must cross the
same 1-2 m gap). Prediction **M1**: the largest single increment in
plain-MPC success occurs between 120° and 180° (the step at which ±90°,
i.e. the lateral sector, becomes visible), not between 87° and 120°.
Prediction **M2**: at 87°/120° MPC-aware's failures remain collisions
(not timeouts) — the governor removes freezes but not blind-side hits.
**Interim 2026-10-16 (8 of 28 cells; 60° and replan-5 pending)**, OP3b
n=40: plain MPC 0.00 (87°) → 0.17 (120°) → 0.45 (180°) → 0.42 (360°);
Reactive 0.00 → 0.17 → 0.23 → 0.23; plain gain 0.00 → 0.00 → +0.23 →
+0.20 (zero-crossing ≈120°). Aware: MPC 0.03 / 0.28 / 0.60 / 0.62, gain
+0.03 / +0.10 / +0.38 / +0.40; aware-MPC timeouts 0.05/0.00/0.00/0.00 vs
plain 0.07/0.10/0.07/0.20. V1 PASS so far (monotone, crossing in
[87,180]); V4 PASS (lidar-mask 87° vs real depth 87°: |Δ| ≤ 0.02 — the
curve is anchored to the real camera); V2 FAIL (87° aware gain +0.03 <
+0.10; collisions 0.93 persist = M2 confirmed); M1 PASS (largest plain-MPC
step is 120→180, +0.28, vs 87→120, +0.17). Unexpected and useful: the
aware instruments help MOST at wide FOV (+0.15-0.20 success at 180/360°,
removing MPC's 20% freeze-timeouts even at 360°) — information gathering
pays once the sensor can see laterally and cannot substitute for it when
it cannot. V3 awaits the replan-5 cells. Not final until all 28 cells.
**FINAL 2026-10-16 (all 28 cells, results/isaac_q1_op3_fov*.json):**
60° plain 0.00/0.00 (MPC c0.47/t0.53) aware 0.00/0.00 (MPC c1.00 — the
governor converts freezes into blind-side collisions); 87°, 120°, 180°,
360° as in the interim. Replan-5: 87° plain Rea 0.25 / MPC 0.05 gain
−0.20, aware −0.20; 360° plain 0.38/0.50 +0.12, aware 0.57 +0.20.
Verdicts: **V1 PASS** (plain MPC monotone 0.00→0.17→0.45→0.42; gain
zero-crossing ≈120°), **V2 FAIL** (87° aware gain +0.03; collisions
0.93), **V3 PASS** (at 87°, slower decisions make it worse: gain 0.00 →
−0.20; at 360°: +0.20 → +0.12), **V4 PASS** (|Δ| ≤ 0.02 vs real camera),
M1 PASS (largest step 120→180), M2 confirmed. Caveat to state: the
reactive instrument's react_time grows with the replan interval, so the
replan-5 reactive cells are also more conservative (Rea rises 0.00→0.25 at
87°); V3 is read on the MPC side and on the gain, and flagged.
Paired bootstrap (identical seeds, n=40) 2026-10-16: plain MPC 87→120
+0.175 [+0.075,+0.300] SIG; 120→180 +0.275 [+0.100,+0.450] SIG; 180→360
−0.025 ns. Aware−plain MPC: @360 +0.200 [+0.050,+0.350] SIG; @180 +0.150
[0.000,+0.300] borderline; @120 +0.100 ns; @87 +0.025 ns. Plain gain
120→180 +0.225 [0.000,+0.450] borderline. Replan-5 vs 1 (MPC): @87 +0.05
ns, @360 +0.075 ns → **V3 downgraded to directional** (point estimates
only). Depth vs mask @87 on the same 40 seeds: MPC identical, Rea −0.025
[−0.075,0.000]. Paper wording now "visibility-gated"; the 120° gate is
stated as geometry-specific, not universal.
Reading: foresight needs a minimum field of view (~120° here); above it,
observability-aware instruments (sensor-horizon governor + rotate-to-look)
roughly double the foresight gain (+0.20 → +0.40 at 360°, +0.23 → +0.38 at
180°) by removing MPC's constraint-freezes; below it nothing recovers the
niche — information gathering pays only when the sensor can be pointed at
the blind side. Post-hoc, labelled; aware instruments never compared to
the Q1 table.

## Isaac depth-FOV: observability deficit — PRE-REGISTERED 2026-10-15 (before any run)

Hypothesis: the law has a third deficit beyond evasion and commitment×latency
— **observability**: when hazards enter from outside the sensor's field of
view, foresight (tracker memory + rollout) carries them forward; reactive
control, memoryless, is blind to them. "Foresight substitutes for field of
view." 2D L4 (detect_range 2.0) was its prototype; never externally validated.

Design (isaac/perception.py + bridge sensor="depth"): forward depth camera,
RealSense-D435-class spec (87° HFOV, 160×120, 0.3–10 m, clipped to 8 m) vs
the existing 360° lidar. Depth → unproject → robot frame → keep 0.1<z<1.5 m →
(a) pseudo-scan over ±43.5°, outside-FOV = max range (unseen = free, the
honest blind spot) → existing `scan`; (b) in-FOV clusters → centroid
detections, **no velocity, no ids**: a nearest-neighbour associator assigns
ids and finite-difference velocity. Controllers untouched.

Fairness: the old lidar runs used PRIVILEGED true mover velocity and ids.
Both columns are rerun with the same associator (lidar keeps true ids +
LOS/range gating but velocity is estimated: `--est-vel`). Old privileged
numbers kept as a reference row, not used in P1–P3.

Matrix, in priority order: OP3, OP3b (crossing hazards: P1/P3), OP1, OP2
(head-on, P2 control), OP4 if time. × {lidar-estvel, depth} × {MPC,
Reactive} × 60 eps, seeds 1e6+ep. gain = MPC − Reactive per cell.

- **P1** (crossing OPs): Δgain = gain_depth − gain_lidar ≥ +0.10 at BOTH OP3
  and OP3b. Falsified if either < +0.10.
- **P2** (head-on control): |Δgain| ≤ 0.05 at OP1 and OP2. If P2 also rises
  ≥ +0.10, something other than observability is acting (e.g. depth-noise
  bias, clustering artefacts) and P1 cannot be attributed — conclusion
  rewritten, not rescued.
- **P3** (mechanism): at OP3/OP3b, Reactive drops more than MPC going
  lidar→depth: (Rea_lidar − Rea_depth) > (MPC_lidar − MPC_depth) + 0.05.
**Design amendment 2026-10-15, logged BEFORE any depth-column run** (only a
2-episode smoke had run): in-Isaac diagnostic showed the depth-derived scan
matches the lidar bin-for-bin inside the 87° FOV, but the corridor's side
walls lie outside the FOV and were rendered as free (8.0 m vs lidar 2.8 m);
both controllers 0/2 in the smoke, i.e. the manipulation was also removing
STATIC geometry, a confound unrelated to the hypothesis (every deployed
depth-camera robot carries a map / local costmap). Amended depth mode:
static geometry (walls, boxes) is provided by an analytic raycast against
the known map and merged (min) with the depth scan; **dynamic hazards are
observable only through the forward depth camera** (scan + detections).
This isolates hazard observability as the single manipulated variable; the
lidar column senses the same static geometry physically, so the columns
differ only in hazard observability. Stated in the paper as "mapped
environment, forward-FOV hazard sensing". Second part of the same
amendment (episode diagnostic, still pre-run): visible box faces clustered
as phantom hazards (4-6 "detections" with 2 movers present) and froze the
MPC into a timeout; depth-mode detections are therefore static-map
filtered (cluster centroid < 0.5 m from any known wall/box face is map, not
hazard) — the lidar column's detections are movers-only by construction, so
this restores parity rather than adding an advantage.
Pre-run observation (same seed, MPC only): lidar-priv and lidar-ev both
succeed; depth freezes to timeout in a concave pocket (box face + wall
corner, all forward bins 1.1-1.6 m, depth scan == lidar bin-for-bin at that
pose, nearest mover 1.6 m outside FOV). Mechanism: late detection of a
crossing mover → divert into pocket → every forward candidate violates the
0.38 m hard margin within the 2.5 s horizon → stop outscores rotation →
MPC constraint-freeze (no deadlock escape; an instrument property shared by
both columns, NOT modified). Expect depth-column MPC losses to show up as
timeouts, reactive losses as collisions — run_validation now records
collision/timeout per cell so P3's mechanism can be read, not inferred.
**Interim log 2026-10-15 (first cells run).** lidar-ev column complete (60
eps, est. velocity): OP3 Rea 0.28 / MPC 0.53 gain +0.25; OP3b 0.27/0.48
+0.22; OP1 0.72/0.93 +0.22; OP2 0.82/0.68 −0.13. Depth OP3: Rea 0.05
(coll 0.95) / MPC 0.00 (**timeout 1.00**, 60/60) gain −0.05 → as run, P1
FAILS at OP3 (Δgain −0.30) and P3 FAILS (MPC drop 0.53 > Rea drop 0.23).
Before accepting: 60/60 MPC timeouts point to a perception defect, not the
hypothesis — the DetectionAssociator deletes unseen tracks and assigns a
NEW id when a mover re-enters the FOV, so the controllers' tracker holds
duplicate ghost tracks (old one coasting ~10 s + new one at v=0) for one
object; lidar ids are true and persistent, so this asymmetry penalises
depth mode beyond the FOV restriction. Hypothesis under test with a diag
(max simultaneous tracks vs 2 movers; ids created). Rule set now: if
confirmed → fix ONLY the associator (persistent coasting tracks,
predicted-position gating), log as a post-first-run amendment, rerun the
depth column in full, and report the OP3 first-attempt cell alongside; the
FOV, tracker, MPC, thresholds and predictions stay untouched. If not
confirmed → the negative stands as the result.
**Diag result: CONFIRMED** — same seed, MPC depth: max 28 simultaneous
tracks for 2 movers, 49 ids created in one episode. Post-first-run
amendment applied exactly as pre-stated: DetectionAssociator replaced by a
persistent-id version (isaac/perception_assoc.py: tracks coast while
unseen, re-detections gated on predicted position with age-widening gate,
dropped after 4 s unseen; velocity = finite difference over the
since-last-seen interval). Nothing else touched. Running depth chain
(defective associator) killed; depth column to be rerun in full. The
first-attempt OP3 depth cell (Rea 0.05 / MPC 0.00, 60/60 timeouts) is kept
in the ledger as results/isaac_q1_op2_depth_v1.json and will be reported.
Persistent associator alone did NOT remove the churn (26 tracks / 59 ids).
Per-event diag located three distinct perception defects, all fixed
2026-10-15 before any rerun: (A) unprojection assumed the nominal 87°
HFOV but the rendered image's actual intrinsics differ — far FOV-edge wall
points were displaced inward 0.5-0.9 m (error ∝ range, points along a
single ray), escaping the 0.5 m static filter as phantom "movers" → now
unproject with the camera's read-back intrinsics matrix; (B) a cube's two
visible faces split into two clusters under 4-connectivity (new id 0.09 m
from an existing track, same frame) → 8-connectivity + merge centroids
< 0.6 m; (C) association gate grew 0.4 m/s, too slow for a first-seen
(v=0) track to be re-acquired after 2 s → 1.5 m/s (hazard-speed scale).
Hypothesis, instruments, FOV, tracker, thresholds untouched.
**Correction after verification**: the read-back intrinsics give HFOV
87.0° (fx 84.3 = nominal) — (A) was NOT an intrinsics mismatch; the
read-back is kept as a safeguard only. The ray-aligned phantoms were
4-connectivity fragments of obliquely-seen wall runs (each fragment short
enough to pass the 1 m extent filter, centroid off the face); (B)'s
8-connectivity merges them into long runs that the extent filter drops.
Verified same seed: max simultaneous tracks 2 (= movers), ids created 6
(was 59), MPC now collides at step 519 (mover 0.75 m) instead of freezing.
One out-of-corridor phantom per episode (y=4.71, beyond the wall) remains;
harmless (cannot block the path), noted not fixed. Perception configuration
FROZEN here; depth column relaunched in full (OP3, OP3b, OP1, OP2).
**FINAL RESULT 2026-10-15 (frozen perception, all four cells verified to
carry the intrinsics line; results/isaac_q1_op{0,1,2,3}_depth.json):**
OP1 lidar-ev +0.22 (R 0.72 / M 0.93) → depth +0.25 (R 0.22 c0.78 / M 0.47
c0.53), Δ +0.03; OP2 −0.13 (0.82/0.68) → −0.25 (0.25 c0.75 / 0.00 c1.00),
Δ −0.12; OP3 +0.25 (0.28/0.53) → −0.05 (0.05 c0.95 / 0.00 t1.00), Δ −0.30;
OP3b +0.22 (0.27/0.48) → −0.02 (0.02 c0.93 / 0.00 c0.77 t0.23), Δ −0.23.
**P1 FAIL, P2 FAIL (OP2 Δ −0.12), P3 FAIL at OP3 and OP3b** (MPC drops
0.53/0.48 > Reactive drops 0.23/0.25). Per pre-set rules → reported as a
pre-registered NEGATIVE: forward-FOV hazard sensing removes the foresight
niche; "foresight substitutes for field of view" is falsified for these
instruments. Mechanism (c/t breakdown + diagnostics): Reactive is blind to
out-of-FOV hazards and collides (0.75-0.95 everywhere); MPC collapses
harder — at slow-robot evasion OPs it constraint-freezes (OP3 100%
timeouts; late-detected crossers + coasting tracks make every forward
candidate violate the hard margin, stop outscores rotation, no deadlock
escape), at the fast-robot commitment OP it commits at 1.8 m/s into hazards
it detects too late (100% collisions). OP1 (benign) keeps its gain (both
degrade proportionally). v1 OP3 cell (defective associator) had the same
headline (0.05/0.00) → the collapse is not a ghost-track artefact.
Refinement of the law: foresight pays where the world outruns the decision
loop AND is observed; under partial observability the memory predictive
control relies on becomes a liability — consistent with late-binding
avoidance / stale-state prediction findings. Design implication: a
predictive controller under restricted FOV needs explicit
information-gathering (REOBSERVE exists in the 2D action set; the MPC
instrument never reobserves by construction). OP4 depth cell not run (was
optional; result decisive without it).
Outcome rules fixed now: P1∧P2∧P3 → "observability deficit" enters the law
as a third term with the Isaac figure; P1 fails → report as a negative
("FOV restriction did not change the foresight niche"); P2 fails → report
the confound, no observability claim; P3 fails with P1 passing → the gain
rose for a reason other than reactive blindness, report mechanism unknown.
Perception-step latency measured separately on Jetson (no closed-loop claim).

## Edge hardware benchmark ★★★ (Jetson Orin Nano Super, 15 W, clocks locked; results/jetson_15w.json)

Real per-decision inference cost on a 67-TOPS-class edge module (JetPack 6.1,
torch 2.5 CUDA, 1000 reps/config, tegrastats power, thermal logged):

- **Deploy selectively, quantified on edge**: dropping the decode heads cuts
  FULL latency 24.6 → 15.2 ms (-38%; richer than the 27% on desktop) and
  collapses all three variants to ~15 ms — the reconstruction heads are a
  pure train-time cost, confirmed in hardware. dr is already decode-free so
  unchanged (15.0 ms). Decisions bit-identical (decode heads unconsumed).
- **K×f budget check (NOT a hardware Pareto — corrected 2026-10-15)**: Jetson
  per-K latency, state decode-off: K1 15 ms, K2 29 ms, K3 43 ms; energy
  89/171/255 mJ/decision; mem 13-16 MB. The Q3 trade itself was measured IN
  SIM (q3v2-alloc, L3, n=100, identical eval seeds 1e6+ep, decide-time
  matched 2.35-2.39 ms): K1@10Hz 0.73 [0.64,0.81] coll 0.23; K2@5Hz 0.81
  [0.73,0.88] coll 0.16; K3@3.3Hz 0.80 [0.73,0.88] coll 0.16. **CIs
  overlap** — direction is consistent and supported by controls (+0.13/member
  at fixed f; −0.05 per halving at K=1; init-only ensembles flat 0.43-0.53),
  not a significant pairwise difference. The Jetson adds only: each K fits
  its sim-rate decision budget (15/100, 29/200, 43/300 ms) → the allocation
  is AFFORDABLE on a 15 W module. Whether it HOLDS with the controller
  running on the module at real latency = hardware-in-the-loop measurement,
  not made, not claimed. An earlier draft labelled sim success with Jetson
  Hz (67/34/23) and called it Pareto dominance — that was a mixed-axis
  overclaim, removed from figure, text, caption.
- **Hardware-in-the-loop K×f — PRE-REGISTERED 2026-10-15, before running.**
  Setup: jetson/hil_eval.py on Orin Nano 15 W; controller (K ∈ {1,2,3} of
  L3_wm_state_s0/s1/s2 — member identity confirmed by reproducing q3v2 K1
  0.74 [0.65,0.82] / K3@10Hz 0.92 [0.86,0.97] vs ledger 0.73/0.91) on GPU
  drives the 2D L3 sim; each decision's measured wall-clock latency sets its
  hold = ceil(lat/B) steps; B = 15 ms per-step budget (≈ single-model
  latency); seeds 1e6+ep, n=300 per cell. Predictions:
  - P-HIL1 (mechanism): measured holds reproduce ~1/2/3 steps for K=1/2/3
    (effective ~10/5/3.3 Hz) — i.e. the hardware induces the C≈K·f trade
    the sim assumed. Falsified if K2 or K3 holds deviate >±0.5 step mean.
  - P-HIL2 (direction): success K2 ≥ K1 and K3 ≥ K1 at B=15 (point
    estimates), collision K2,K3 < K1.
  - P-HIL3 (significance, the open question): with n=300, the K2−K1
    difference's bootstrap 95% CI excludes 0. We state this as uncertain;
    sim n=100 gave +8 pts with overlapping CIs. If the CI includes 0, the
    paper reports "direction consistent, not significant at n=300" and
    does NOT upgrade the claim.
  - P-HIL4 (budget sweep, if time): at B=45 ms every K runs at 10 Hz and
    K3 reaches the ~0.91 ceiling — diversity wins outright once the budget
    stops binding; the trade only exists when latency exceeds the budget.
  **Deviation logged 2026-10-15 BEFORE the run**: executed in MAXN_SUPER
  mode, not 15 W — the board came back from its brown-out in MAXN_SUPER and
  switching requires sudo that could not be exercised remotely at run time.
  Expected effect: per-decision latency ~8-10% lower than the 15 W
  benchmark (smoke: 13.9/39.6 ms vs 15.2/43.5 ms); holds unchanged (1/2/3)
  since ceil(13.9/15)=1, ceil(~27/15)=2, ceil(39.6/15)=3, so the C≈K·f
  mechanism and all four predictions are unaffected. Paper will state the
  mode used. If a 15 W rerun becomes possible it supersedes this one.
  **RESULT 2026-10-15 (results/hil_b15.json, hil_analyze.py): ALL PASS.**
  K1 0.713 [0.660,0.767] coll 0.267 lat 13.7ms hold 1.00 → 10 Hz; K2 0.833
  [0.790,0.877] coll 0.133 lat 26.3ms hold 2.00 → 5 Hz; K3 0.803
  [0.760,0.850] coll 0.157 lat 39.1ms hold 3.00 → 3.3 Hz (n=300 each).
  P-HIL1 holds exactly 1/2/3 ✓. P-HIL2 direction ✓. P-HIL3 paired bootstrap
  (identical episodes): K2−K1 +0.120 [+0.067,+0.173] SIGNIFICANT; K3−K1
  +0.090 [+0.037,+0.143] SIGNIFICANT; collision K2−K1 −0.133 [−0.187,−0.080],
  K3−K1 −0.110 [−0.163,−0.057]. Per pre-set rule → Q3 claim upgraded to
  "significant hardware-in-the-loop"; fig:jetson right panel now plots the
  HIL cells (sim overlay removed). Mode deviation (MAXN_SUPER) stated in
  paper. K2 vs K3 not tested pairwise (not pre-registered).
  Outcome rules fixed in advance: P-HIL1 fail → the HIL numbers are not
  comparable to the sim cells, report as such; P-HIL2 fail → the sim
  allocation result does not survive hardware latency jitter, report as a
  negative; P-HIL3 pass → upgrade the Q3 claim to "significant on hardware"
  with the HIL numbers replacing the sim overlay in fig:jetson right panel.
- Figure: results/jetson_edge.png. Operating point stated: 15 W mode (the
  resource-constrained framing); MAXN SUPER (25 W) available for a second
  curve if wanted.

## Q1 — When is foresight worth computing? ★★★

- L0→L1 boundary condition: kinematic instant-stop world gives reactive 0.90
  and prediction no niche; inertia costs reactive 13 pts while inertia-aware
  MPC holds (foresight worth ~16 pts). (3-seed-stable baselines)
- Two-axis characterization (`results/q1v2_two_axis.png`, 16 configs × 200
  eps): foresight gain has TWO independent sources — commitment deficit
  (can't stop) and evasion deficit (can't outmaneuver hazards). Low-low
  corner: gain +0.13 (reactive sufficient, 0.84-0.86); monotone rise along
  each axis to +0.36/+0.38; capability ceiling in the high-high corner
  (MPC itself fails, 0.66, gain recedes).
- v1 autopsy (single-variable collapse FAILED, r≈0) is part of the finding:
  d_commit alone does not govern gain; speed also moves relative hazard
  authority. 36-config table in `results/q1_commitment.json`.

## Q2 — How much foresight is enough? ★★

- The dangerous horizon is ≈ the commitment horizon: at brake 1.2, H=10-12
  is the WORST choice (3-seed means 0.34/0.36 vs 0.54 at H=15, 0.43 at
  H=8); label noise concentrates exactly in the decision-critical band when
  the horizon boundary sits on it. Design rule: choose H well past
  H_commit; "almost enough" is worse than "clearly short".
- Mechanism probe-verified twice: risk-underfit band tracks the label
  horizon (H=10 → band 0.9-1.5 m; H=15 → band ~1.6 m); the L1 pipeline's
  H=10→15 jump (0.36-0.41 → 0.67-0.80 across all variants) is the
  large-scale echo.
- ✗ cross-config tracking NOT confirmed: brake 0.6 curve flat (0.45-0.65),
  predicted dip shift to H≈17 absent. Claim stays a design rule, not a law.

## Q3 — How should limited compute be allocated? ★★★

- Fixed C≈K·f on L3 (decide-time matched 2.35-2.39 ms): K1@10Hz 0.73 →
  K2@5Hz 0.81 → K3@3.3Hz 0.80. Controls: +0.18 for two extra members at
  fixed f (K3@10Hz 0.91 vs K1@10Hz 0.73; there is no K2@10Hz cell, so the
  earlier "+0.13 per member" was not derivable — corrected 2026-10-21);
  freshness −0.05 per halving at K=1. Ceiling K3@10Hz 0.91.
- ✗ Same-data members are worthless: 10-member init-only ensembles flat at
  0.43-0.53 for every (K,f). **Diversity must come from data histories** —
  ties directly to the counterfactual-coverage theme.
- Statement: given one extra unit of compute, buy a diverse-data second
  opinion, not a fresher plan (within the tested staleness range).

## Ordering result (the "why learn" answer) ★★★ (config-level)

L3 (hidden drag + slip, MPC nominal): **Oracle-MPC 0.98 > learned ensemble
0.91 [0.85,0.96] > reactive 0.81** at 10 Hz; the learned edge over reactive
grows with mismatch (L1 +0.02 / L2 −0.01 / L3 +0.10); 1 Hz remains
reactive's domain (0.64 vs 0.75). Feedback-robustness boundary: ±15%
drag/slip/100 ms delay leave receding-horizon MPC untouched (0.97-0.98,
3 seeds) — mismatch alone does not justify a learned WM; the advantage
must come from what feedback cannot correct.

## Boundary results

- **Delay breaks memoryless WMs** ★★★: L2 3-seed — WM −10 pts vs L1 while
  baselines unchanged; the actuation queue is hidden state.
- **History restores it** ★ (directional): d3: k0 0.21 → k1/k3 0.45-0.47;
  but d1 non-monotone at single-seed noise. Saturation-tracking unproven;
  replication cost 18-40 h (decision pending).
- **Training-variance dominance** ★★★: identical losses, closed-loop
  0.68/0.52/0.30; offline metrics (loss, probe AUC, regret) fail to predict
  closed-loop; every headline number is multi-seed or ensemble-based.

## Methods that made the numbers real (paper §method / appendix)

Held exploration; absorbing windows (~50× crash supervision); counterfactual
DAgger (ε=0.2); H past commitment; pos_weight insensitivity; train richly /
deploy selectively (aux decoders dropped bit-identically, 2.28→1.66 ms);
cross-pipeline deep ensembles.

## Q4 / L4 — When must observation be bought? ★★ (mechanism side ★★★, learned side pending)

- **The sensing niche must be created before it can be studied** (premise
  calibration): with full-range default sensing, stale-MPC holds 0.95 and
  oracle sensing adds ≤0.04 — no niche. Dual-mode sensing (low-power default
  detects movers only within 2.0 m; REOBSERVE buys one full-range clean
  scan) opens the gap: stale 0.85 vs oracle 1.00 (+0.15). Detection range
  must undercut the commitment envelope for feedback to fail — the sensing
  analog of Q1's foresight niche.
- **Sensing-cost sweep** (c ∈ {1,2,3,5,10} substeps, 6 policies × 100 eps,
  `results/l4_sensing.json`): fixed periodic sensing beats never-sensing at
  cheap cost (0.93-0.94 vs 0.85) and INVERTS at c=10 (0.75 < 0.85); even
  oracle timing degrades to 0.74 at c=10 — sensing has a hard price
  ceiling. Middle-region ordering: oracle 0.97-0.99 > fixed 0.93 > stale
  0.85 ≈ hand-coded uncertainty threshold 0.84. **Timing is worth more than
  frequency** (oracle-fixed gap at equal cost).
- **Sensing decisions cannot be committed**: under held-action staleness
  (replan interval 5), oracle sensing turns NEGATIVE (−0.18/−0.23) — a
  reobserve command held for 0.5 s freezes the robot in traffic. Sensing
  actions do not amortize; they require fresh decisions.
- ✗ **Both learned components fail to exploit the sensing niche.** Full
  learned control collapses under impoverished sensing (0.43 vs MPC 0.85);
  the hybrid (MPC control + WM-predicted risk as sensing trigger,
  `WMSensingController`) sits flat at 0.84-0.85 across all costs — level
  with never-sensing and the hand-coded threshold. The timing value exists
  (oracle−fixed ≈ +0.05, oracle−stale ≈ +0.13) but our learned signals do
  not capture it; periodic scheduling already claims most of the niche.
  Honest chapter: "when to look" is real value that remains unclaimed.

## Not yet done

Jetson latency/energy (Edge numbers currently zero; needs user hardware).
Failure taxonomy figure. 5-seed hardening of headline cells before
submission. History-ablation replication (directional ★; appendix
candidate). Full four-question draft (evidence complete, including the Q4
learned-side negative).

## Week-4 — Structured decoding: analytic geometry on learned STATE predictions — PRE-REGISTERED 2026-11-08 (written before any run; instance <cloud-instance-ip> provisioned the same day)

Why (from Weeks 1–3 + Round 2): the learned risk head must represent a
SHARP geometric function (running-min clearance < 0.38 m over a candidate
trajectory) and it represents a SMOOTH state-level one instead
(candidate-level corr with the ramp −0.09; scale never reaches the gate;
fine-tuning lifts infeasible AND feasible risk together). The analytic MPC
succeeds because its model only does the smooth part (extrapolate tracks and
ego) and the geometry is computed. The "state" variant's head_state already
decodes, at every rollout step and conditioned on the candidate actions, the
32-d state vector INCLUDING the K_TRACKS tracks (rel pos, rel vel, radius)
in the robot frame — i.e. an action-conditioned prediction of future hazard
geometry that has never been used for control. Plan: compute clearance from
the decoded tracks and drive the Week-2 S1 selector with it; the risk head is
bypassed. No training in Steps 1–3.

Fixed settings: ckpt/iwm_op3b_bc (5 members, variant state, horizon 25),
S1 selector exactly as Week-2 (hard 0.38, soft 0.70, λ_risk 4.0, λ_c 0.3,
inc 0.08, τ −1, fallback = max-clearance candidate, no intervene/Q heads);
dynamic clearance_k(t) = ‖decoded rel-pos_k(t)‖ − radius_k, running-min over
t and k, ensemble MEAN of decoded positions; static clearance from the
analytic rollout_pose against the CURRENT grid (walls do not move); final
clearance = min(static, dynamic). Frozen variant = zero the track velocities
in the INPUT vec (as in Weeks 1–3). Dev seeds 2e6+ep; frozen test 1e6+ep
untouched; collection seeds 3e6+ep not used.

Step 1 — noise-tolerance curve (Isaac, dev 60 eps/cell, S1 analytic):
perturb each track's position by N(0, σ_p²) per axis and velocity by
N(0, (σ_p/1 s)²) ONCE per decision (same realisation for all 48 candidates,
i.e. a state-level model error), σ_p ∈ {0.1, 0.2, 0.3, 0.5} m, dynamic only
(σ_p = 0 is Week-2 S1d = 0.52). Output: success vs σ_p. Reading: σ* = the
largest σ_p whose success ≥ 0.30 (CP95 lower > 0.10). σ* is the position
accuracy a learned state predictor must reach at the decisive steps; it is
reported whatever it is.

Step 2 — offline decode test (local CPU, no new simulation): for the
17,757 learner-visited states (results/w3_states.npz), the MPC-collected
states (w3_mpc_states.npz) and the 98 Phase A states, roll all 48
candidates through the 5 members with decode=True, take the decoded tracks,
compute the clearance above and compare with (a) the analytic ramp labels
(w3_labels.npz / recomputed) — candidate-level corr per state, gate recall
on analytically-infeasible candidates, false-reject on feasible, clearance
error (m) by rollout step; (b) the 686 Phase A TRUE branches —
episode-clustered AUC and gate (clearance < 0.38) recall on truly
unrecoverable branches, late (step > 32) and early split, against the
learned risk head (0.52 / 0.00) and the analytic ramp (0.77 / 0.41).
Entry criterion for Step 3 (either): late-state true-branch gate recall
≥ 0.50 with false-reject ≤ 0.10; OR track-position RMSE at rollout step 10
on learner-visited states ≤ σ* from Step 1. If neither holds the existing
checkpoint does NOT go closed-loop; the next step is a separately
pre-registered residual model (analytic CV prediction + learned residual).

Step 3 — closed loop (Isaac dev 60 eps): the decoded-geometry S1
controller, dynamic and frozen. Pass: success ≥ 0.30 (CP95 lower > 0.10)
AND dynamic − frozen same-seed paired CI > 0 (scripts/diag_week2_analyze.py
machinery). Also recorded: fallback rate, gated fraction, decoded-vs-analytic
clearance disagreement rate at decision time.

Step 4 — one frozen-test run (1e6+ep) only if Step 3 passes; reported
whatever it shows. Nothing from Steps 1–4 enters the CVPR main text, which
stays frozen; it decides §8's framing for the ICAPS version only if Step 4
is run.
Launch log 2026-11-08 (after the pre-registration above was written): A10
<cloud-instance-ip> set up with isaac/setup_instance.sh; Step 1 noise cells
N010 N020 N030 N050 started 23:43 local (isaac/diag_week4.py, PID file
isaac/logs/week4_noise.pid, out results/diag_week4.json); Step 2b Phase A
decode replay started 23:52 as a second Isaac instance
(isaac/diag_week4_offline.py → results/diag_week4_offline.json); Step 2a
offline decode on w3_states + w3_mpc_states running locally on CPU
(scripts/week4_decode_offline.py → results/week4_decode_offline.json).
Smoke (200 states/dataset, before the full run): decoded-geometry vs
analytic ramp candidate-level corr 0.82 / 0.76, gate recall on analytically
infeasible candidates 0.90 / 0.83, false-reject 0.09 / 0.09 (learner /
MPC states) — against −0.09 / 0.00 for the risk head in Week 3. Added two
metrics to the Step 2a script after the smoke, before the full run:
nearest-assignment track position error (decoded slots can reorder, so the
slot-wise RMSE is not meaningful) and running-min clearance |error| by step.
Entry criteria unchanged.

**Week-4 Step 2b RESULT 2026-11-08** (isaac/results/diag_week4_offline.json,
scripts/week4_phaseA_analyze.py; 98 states, 686 true branches, 59 episode
clusters; 65/98 states have NO tracked hazard, so there the decoded and
analytic clearances coincide — static walls only):

| true-branch metric (episode-clustered 95%) | analytic clearance | DECODED geometry | learned risk head |
|---|---|---|---|
| AUC, all 98 | 0.778 [0.70,0.85] | 0.771 [0.69,0.85] | 0.520 |
| gate recall / false-reject, all | 0.406 / 0.044 | 0.336 / 0.031 | 0.000 / 0.000 |
| AUC, late (step>32, n=19, 133 pairs) | 0.796 [0.67,0.90] | 0.660 [0.54,0.79] | 0.734 |
| gate recall / false-reject, late | 0.761 / 0.323 | **0.535 [0.42,0.66] / 0.226** | 0.000 / 0.000 |
| candidate-level gate agreement decoded vs analytic | — | 0.936 (17/98 states differ) | — |

Verdict against the pre-registered entry criterion: late-state recall
≥ 0.50 PASSES (0.535) but false-reject ≤ 0.10 FAILS (0.226); the OR
branch cannot pass (nearest-assignment track RMSE at step 10 is 1.30 m on
learner-visited states, above any σ tested in Step 1). **Step 3 is NOT run
with the existing checkpoint**, as pre-registered. Note for the record
(not a criterion change): the analytic reference itself has late-state
false-reject 0.323, so the ≤ 0.10 bound was set below what the reference
achieves; the criterion was mis-calibrated, and we keep the consequence.
Reading: the decoded tracks recover most of the gate that the risk head
never reached (recall 0 → 0.54 on the decisive late states) but are a
degraded constant-velocity extrapolation (AUC 0.66 vs 0.80); the
remaining gap is track-prediction accuracy, not the decision rule.
Next (to be pre-registered separately, per the Week-4 text): residual
model = analytic CV extrapolation + learned residual on the existing
latent, trained on the collected trajectories; then Step 2 → Step 3 again.
Step 2a full result (results/week4_decode_offline_v2.json; 17,757 learner
states / 15,138 MPC states): all-pairs candidate corr 0.77 / 0.75, gate
recall 0.87 / 0.83, false-reject 0.10 / 0.09 — but the static (wall) term is
binding for 32% / 19% of pairs and carries most of that agreement.
DYNAMIC-ONLY (static not binding): gate recall on dynamically-infeasible
candidates 0.52 / 0.46 (57k / 55k pairs), false-reject 0.10 / 0.09,
candidate corr 0.21 / 0.20; decoded slots essentially never vanish
(0.1%). Running-min clearance |err| 3 → 10 cm by step (static-dominated);
nearest-assignment track position RMSE 0.53 → 1.30 → 2.19 m at steps
1 / 10 / 25. Same picture as Phase A: the decoder is a degraded CV
extrapolation that catches about half of the dynamically infeasible
candidates; the risk head caught 3%.

## Week-4b — Residual track predictor on the existing latent — PRE-REGISTERED 2026-11-08 (written before any training; the Week-4 fallback)

Model: one new head on the existing "state" members' GRU latent,
head_resid: latent → K_TRACKS × 2, predicting at every rollout step k the
residual of each t=0-present track's position relative to the analytic
constant-velocity (CV) extrapolation, both expressed in the robot frame at
step k (ego motion from the nominal unicycle rollout of the executed
actions, v0 from the state). Encoder, GRU and all other heads FROZEN; only
head_resid trains. Deployment clearance_k(t) = ‖CV_k(t) + resid_k(t)‖ −
radius_k (running min over t, k), static clearance from the current grid as
in Week-4; S1 selector unchanged; frozen variant zeroes the input track
velocities. No other change.
Targets: for each start t and k ≤ 25 with t+k inside the episode, observed
tracks of vec[t+k] nearest-assigned (≤ 1.5 m) to the frame-converted CV
slots; unmatched → masked. Loss = masked MSE in metres. Data = the Isaac
OP3b trajectories already on disk: data/iop3b_base.npz (100k),
iop3b_boundary.npz (130k), iop3b_clean/dagger/dagger2, results/w3_mpc_states
(15k), results/w3_states (18k, learner); split by episode 90/10; none of
these are dev (2e6+) or frozen (1e6+) seeds. Budget fixed: AdamW 3e-4,
10 epochs, 256 starts × 25 steps per batch, 5 members (one head each,
init seeds 0–4), epoch chosen on validation loss. Reported whatever it
shows: validation residual RMSE by step vs the zero-residual CV baseline.
Expectation stated in advance: Isaac movers are close to constant-velocity,
so the attainable gain over CV is small; the realistic positive outcome is
"learned predictor reaches the analytic reference", which would be the
first non-zero learned closed-loop result in Isaac and would establish the
factorisation claim (learn the smooth state, compute the sharp geometry).
Entry to Step 3 (both): Phase-A late-state true-branch gate recall ≥ 0.60
with false-reject ≤ 0.35 (the analytic reference's own late false-reject
is 0.32; the Week-4 bound of 0.10 was mis-set); AND dynamic-only offline
gate recall on learner-visited states ≥ 0.70 with false-reject ≤ 0.12.
Step 3 / Step 4 and their pass rules exactly as Week-4 (dev 60 eps, success
≥ 0.30 with CP95 lower > 0.10 AND dynamic − frozen paired CI > 0; one
frozen run only if passed). CVPR text frozen; ICAPS §8 only.
Week-4b note written before any 4b result (2026-11-08, training running on
the A10, logs/train_resid.log): a pipeline check with a 1-epoch smoke head
shows that the residual design makes the Week-4 entry criterion #2
(dynamic-only agreement with the ANALYTIC ramp on learner-visited states)
near-trivial — CV + small residual ≈ CV, so recall 0.99 by construction.
That criterion therefore carries no information for 4b and is kept only
as a sanity check; the operative entry criterion is #1, the Phase-A
TRUE-branch late-state gate recall ≥ 0.60 with false-reject ≤ 0.35, and
the only question 4b can answer positively is whether a learned predictor
reaches (or improves on) the analytic reference against TRUE outcomes and
in closed loop. First training epochs (member 0): validation residual RMSE
0.166/0.314/0.418 m at steps 1/10/25 vs the CV baseline 0.157/0.352/0.450.
**Week-4b training RESULT 2026-11-08** (ckpt/iwm_op3b_w4, train_report.json;
~300k start states from 1,240 episodes, 10% of episodes held out): all five
members' best epoch = 10 (the fixed budget; still improving, NOT extended).
Validation residual RMSE at steps 1 / 10 / 25: 0.156–0.161 / 0.288–0.293 /
0.395–0.403 m vs the zero-residual CV baseline 0.157 / 0.352 / 0.450 m —
an 18% / 12% reduction at 1 s / 2.5 s, none at 0.1 s. Phase-A replay in
residual mode and the local offline residual test launched right after.
**Week-4b Step 2b RESULT 2026-11-08** (isaac/results/diag_week4b_offline.json;
same 98 Phase A states / 686 true branches, residual model = analytic CV +
learned residual, ensemble mean):

| true-branch metric (episode-clustered 95%) | analytic clearance | CV + RESIDUAL | learned risk head |
|---|---|---|---|
| AUC, all 98 | 0.778 [0.70,0.85] | 0.780 [0.70,0.86] | 0.520 |
| gate recall / false-reject, all | 0.406 / 0.044 | 0.402 / 0.033 | 0.000 / 0.000 |
| AUC, late (n=19, 133 pairs) | 0.796 [0.67,0.90] | **0.824 [0.70,0.93]** | 0.734 |
| gate recall / false-reject, late | 0.761 / 0.323 | **0.746 [0.57,0.90] / 0.242** | 0.000 / 0.000 |
| candidate-level gate agreement with analytic | — | 0.994 (14/98 states differ) | — |

Entry criterion #1 MET: late recall 0.746 ≥ 0.60, false-reject 0.242 ≤
0.35. The residual model matches the analytic reference's recall and
lowers its false-reject (0.32 → 0.24) with a higher late AUC — i.e. the
learned predictor reaches, and on these states slightly improves on, the
analytic reference against TRUE outcomes. Criterion #2 (local offline,
near-trivial by construction) pending at the time of writing; Step 3
(Rd/Rf, dev 60 eps) launches only once both are recorded.
Criterion #2 recorded 2026-11-08 (results/week4b_resid_offline.json,
learner-visited states): dynamic-only gate recall 0.951, false-reject
0.016, dynamic-only candidate corr 0.77 — PASS (near-trivial, as noted).
Both entry criteria met → **Step 3 LAUNCHED** on the A10: isaac/diag_week4.py
cells Rd / Rf (CV + residual through the S1 selector, dynamic / frozen input
velocities), dev seeds 2e6+ep, 60 episodes each, out
results/diag_week4b.json, log isaac/logs/week4b_closed.log. Pass rule as
pre-registered: success ≥ 0.30 (CP95 lower > 0.10) AND Rd − Rf same-seed
paired CI > 0. Reference on the same seeds: S1d 0.52 (analytic), S1f 0.33.
**Week-4 Step 1 RESULT 2026-11-08** (isaac/results/diag_week4.json; S1
analytic controller, state-level track noise, dev 60 eps/cell, same seeds as
Week-2 S1d = 0.52):

| σ_p | success [CP95] | coll | timeout | fallback | paired vs S1d |
|---|---|---|---|---|---|
| 0.1 m | 0.467 [0.34,0.60] | 0.17 | 0.37 | 0.10 | −0.05 [−0.22,+0.12] |
| 0.2 m | 0.550 [0.42,0.68] | 0.28 | 0.17 | 0.08 | +0.03 [−0.13,+0.20] |
| 0.3 m | 0.450 [0.32,0.58] | 0.47 | 0.08 | 0.09 | −0.07 [−0.25,+0.12] |
| 0.5 m | 0.417 [0.29,0.55] | 0.52 | 0.07 | 0.11 | −0.10 [−0.25,+0.05] |

Reading: success clears the ≥ 0.30 bar at every σ tested, so σ* = 0.5 m
(the largest value run; the curve is not saturated and σ* is a lower bound
on the true tolerance). The noise does not remove successes so much as
convert timeouts into collisions (0.15 → 0.52 as σ grows): the S1 margin
term absorbs position error on the success side while the hard gate's
protection erodes. Consequence for the entry criteria: the Week-4 "RMSE@10
≤ σ*" branch would have been met by the residual model (validation RMSE
0.29 m at step 10) but NOT by the raw decoder (1.30 m); both verdicts
above stand unchanged.
**Week-4b Step 3 RESULT 2026-11-08** (isaac/results/diag_week4b.json; dev
seeds 2e6+ep, 60 eps/cell; CV + learned residual through the S1 selector):

| cell | success [CP95] | coll | timeout | fallback | gated frac | gate ≠ analytic (decisions) |
|---|---|---|---|---|---|---|
| Rd (dynamic) | **0.433 [0.306, 0.568]** | 0.22 | 0.35 | 0.135 | 0.34 | 0.18 |
| Rf (frozen input velocities) | 0.283 [0.175, 0.414] | 0.45 | 0.27 | 0.011 | 0.18 | 0.19 |

Same-seed paired bootstrap (20k):
Rd − Rf **+0.150 [−0.017, +0.300]**, wins 17 / losses 8 / ties 35;
Rd − S1d (analytic S1) −0.083 [−0.233, +0.067], 9/14;
Rd − Fd (analytic MPC) −0.017 [−0.167, +0.133], 10/11;
Rf − S1f −0.050 [−0.217, +0.133];
Rd − Ap (risk-head learned controller, Week-2) +0.433 [+0.317, +0.567], 26/0.

Verdict against the pre-registered pass rule: clause 1 MET (0.433, CP95
lower 0.306 > 0.10); clause 2 NOT MET — the dynamic − frozen paired CI
includes zero by 0.017. **Step 3 FAILS as pre-registered; Step 4 (frozen
test) is NOT run.** Recorded without adjustment. For context (not a
re-analysis): the analytic S1's own dynamic − frozen contrast on these
seeds was +0.18 [+0.03, +0.33] (Week-2), so the learned residual's +0.15
is of the same size with the same n and misses by the width of one
episode in sixty; this is a power question at the pre-registered n, not
evidence against anticipation flowing through the learned predictor.
What the cells do establish: the first non-zero learned closed-loop result
in Isaac across four weeks and eight rounds (0.00 → 0.43), statistically
indistinguishable from the analytic MPC on the same seeds, and +0.43
[+0.32, +0.57] over the risk-head controller with the identical selector —
the gap was the factorisation (learn the smooth state, compute the sharp
geometry), not the decision rule.
Options, both requiring a NEW pre-registration before any run: (i) a
replication on fresh dev seeds 2e6+60…119 (Rd/Rf, 60 each), pass rule
evaluated on the replication alone; (ii) nothing further — report Weeks
1–4b as they stand. The frozen test seeds 1e6+ep remain untouched.

## Week-4c — Independent replication of Week-4b Step 3 — PRE-REGISTERED 2026-11-08 (user's protocol; written before any run)

Status of the record: Week-4b Step 3 FAILED its pre-registered pass rule
(Rd − Rf +0.150 [−0.017, +0.300]) and that verdict STANDS. This round is
an independent replication study, not an extension of the first run; it
is not a pooled analysis and a pass here does not retroactively convert
the first round into a pass. The two rounds will be reported side by side
as two independent 60-episode tests, each with its own verdict.
Design (nothing else may change): cells Rd / Rf exactly as Week-4b
(isaac/diag_week4.py ResidualGeometryController; checkpoint
ckpt/iwm_op3b_w4 frozen; S1 selector, λ 4.0 / 0.3 / 0.08, τ −1, hard 0.38,
soft 0.70, fallback max-clearance; no threshold, hyper-parameter or code
change beyond a seed-offset argument); NEW dev seeds 2e6+60 … 2e6+119
(60 episodes per cell, same-seed paired); primary metric = paired success
difference Rd − Rf; pass = the replication set's own 20k paired-bootstrap
95% CI lower bound > 0. Frozen test (1e6+ep) runs once, only if this gate
passes. Power note recorded in advance: with the Week-4b interval width, a
true effect of +0.15 has roughly a 40–50% chance of clearing the bound at
n = 60, so a second miss does not by itself refute the mechanism.
Three statements kept distinct in all reporting: (supported) state-residual
prediction + analytic geometry beats directly learned scalar risk for this
closed-loop task; (not yet passed) the dynamic − frozen anticipation gain;
(not claimable) equivalence of Rd with the analytic MPC — a non-detected
difference is not equivalence.
**Week-4c replication RESULT 2026-11-08** (isaac/results/diag_week4c.json;
fresh dev seeds 2e6+60 … 2e6+119, 60 eps/cell, checkpoint and controller
frozen, nothing changed but the seed offset):

| cell | success [CP95] | coll | timeout | fallback | gated frac |
|---|---|---|---|---|---|
| Rd (dynamic) | **0.600 [0.465, 0.724]** | 0.22 | 0.18 | 0.084 | 0.29 |
| Rf (frozen input velocities) | 0.200 [0.108, 0.323] | 0.50 | 0.30 | 0.000 | 0.19 |

Rd − Rf, replication set only, same-seed paired bootstrap (20k):
**+0.400 [+0.267, +0.533]**, wins 26 / losses 2 / ties 32 → **PASS** (CI
lower bound > 0, as pre-registered).
Interpretation rules as pre-registered: Week-4b round 1 (+0.150 [−0.017,
+0.300], FAIL) and Week-4c round 2 (+0.400 [+0.267, +0.533], PASS) are
reported side by side as two independent 60-episode tests; no pooling;
round 1's verdict stands. The frozen-test gate (one run on 1e6+ep) is now
OPEN but the frozen test has NOT been run — the user asked to hold it.
No analytic reference exists on seeds 2e6+60…119 (Week-2 S1d/S1f were on
2e6+0…59); the Rd 0.600 must not be compared with the first block's S1d
0.52. Statements kept distinct: (supported) state-residual + analytic
geometry beats learned scalar risk for this task, and anticipation flows
through the learned predictor (dynamic > frozen, round 2); (not claimable)
equivalence with the analytic MPC.

## Week-4 FROZEN TEST + matched analytic reference — PROTOCOL LOCKED 2026-11-09 (user's decision after the Week-4c pass; written before any run)

Decisions (user): run the frozen test once; run analytic S1d/S1f on the
Week-4c seed block as a reference; checkpoint ckpt/iwm_op3b_w4 and the
controller/hyper-parameters frozen (Week-4c version); NO follow-up runs,
re-selection or added seeds based on the frozen result; Week-4b's failed
verdict is not rewritten by Week-4c or by this test; three rounds reported
separately, never pooled.

Frozen seed block — disclosure and choice. The frozen block is 1e6+ep.
Its first 40 episodes (1e6+0 … 1e6+39, Phase A collection, 2026-10-16)
supplied the 98 divergence states whose TRUE-branch labels were the
Week-4 / Week-4b ENTRY criterion (a go/no-go selection step), so those
episodes are no longer untouched by model selection even though no
parameter was ever trained on them. To keep the frozen test clean of any
selection, the single frozen run uses seeds **1e6+60 … 1e6+119** (inside
the frozen block, disjoint from the Phase A episodes 0–39 and from the
never-run 40–59 margin). Nothing in the residual training data
(data/iop3b_*.npz: original collection seeds; results/w3_*: 3e6 / 4e6)
or in the dev runs (2e6+0 … 119) touches the 1e6 block.

Frozen analysis (fixed): cells Rd / Rf on 1e6+60…119, 60 episodes each,
strictly same-seed paired; primary Δ_frozen = Success(Rd) − Success(Rf),
20k paired bootstrap 95% CI; also success / collision / timeout with
Clopper–Pearson 95%, wins/losses/ties. Pass: CI lower bound > 0. If it
passes the supported statement is "dynamic state information contributes
to closed-loop planning performance through the learned predictor under
the tested protocol"; if not, the result is reported as is and nothing is
re-run. Equivalence with the analytic MPC is not claimable either way.
Reference (auxiliary, never a basis for touching Rd/Rf): analytic S1d /
S1f on the Week-4c dev block 2e6+60…119, 60 each, to put Week-4c's Rd
0.600 / Rf 0.200 next to the analytic instrument on the same seeds and to
compare the dynamic − frozen gain of the learned residual predictor with
the analytic one.
Launch: isaac/diag_week4.py --seed-base 1000000 --seed-offset 60 --cells Rd Rf
→ results/diag_week4_frozen.json; --cells S1d S1f --seed-offset 60 →
results/diag_week4c_ref.json. Two Isaac instances in parallel.
**Matched analytic reference RESULT 2026-11-09** (isaac/results/diag_week4c_ref.json;
S1 analytic instrument on the Week-4c block 2e6+60…119, 60 eps/cell):
S1d 0.433 [0.31,0.57] (coll 0.18, tout 0.38, fallback 0.17); S1f 0.283
[0.18,0.41] (coll 0.38). Same-seed paired: S1d − S1f +0.150 [+0.017,
+0.283] 14/5 (the analytic instrument's own anticipation gain on this
block; Week-2's on block 0–59 was +0.18). Learned residual vs analytic on
the same seeds: Rd − S1d +0.167 [+0.000, +0.333] 19/9 — the interval
touches zero; reported as "no detected difference, point estimate in the
learned model's favour", NOT as superiority; Rf − S1f −0.083 [−0.217,
+0.050]. Auxiliary only; Rd/Rf untouched. Note the block effect: analytic
S1d is 0.52 on block 0–59 and 0.43 on block 60–119, so cross-block
comparisons of absolute success are not meaningful — only same-seed
pairs are.
**FROZEN TEST RESULT 2026-11-09** (isaac/results/diag_week4_frozen.json;
seeds 1e6+60 … 1e6+119, 60 eps/cell, same-seed paired; checkpoint
ckpt/iwm_op3b_w4 and S1 controller unchanged; single run, as locked):

| cell | success [CP95] | collision [CP95] | timeout [CP95] | fallback | gated frac |
|---|---|---|---|---|---|
| Rd (dynamic) | **0.417 [0.291, 0.551]** | 0.283 [0.18, 0.41] | 0.300 [0.19, 0.43] | 0.132 | 0.34 |
| Rf (frozen input velocities) | 0.200 [0.108, 0.323] | 0.517 [0.38, 0.65] | 0.283 [0.18, 0.41] | 0.008 | 0.18 |

Δ_frozen = Success(Rd) − Success(Rf) = **+0.217 [+0.050, +0.383]**,
wins 20 / losses 7 / ties 33 → **PASS** (CI lower bound > 0). Paired
collision difference −0.233 [−0.367, −0.083].
Supported statement (as pre-written): dynamic state information
contributes to closed-loop planning performance through the learned
predictor under the tested protocol. Three rounds, reported separately
and never pooled: Week-4b dev block 0–59 +0.150 [−0.017, +0.300] FAIL;
Week-4c dev block 60–119 +0.400 [+0.267, +0.533] PASS; frozen block
1e6+60–119 +0.217 [+0.050, +0.383] PASS. Not claimable: equivalence with
the analytic MPC (no analytic cell exists on the frozen block, and none
will be run — the frozen block is now spent). No further runs follow from
this result. Learned closed-loop line: 0.00 across Weeks 1–3 and Round 2
→ 0.42 on the frozen test with the residual factorisation.

## Post-hoc audits 2026-11-09 (existing per-episode logs only; no new simulation; nothing re-tuned)

(a) Is the "frozen input velocity" ablation out-of-distribution for the
learned components? YES. In the residual training data (343,864 states,
522,624 present tracks) only 0.11% of present tracks have |v| < 0.05 m/s;
the movers run at 0.9 m/s (5/50/95% speed quantiles all 0.90). Zeroing the
input velocities therefore feeds the encoder/residual head an input it
never saw. Consequence: Rd − Rf mixes (i) the value of motion information
with (ii) any OOD damage to the learned component in Rf. The analytic
instrument has no such confound (S1d − S1f = +0.18 / +0.15 on the two dev
blocks). Decomposition on block 60–119 from existing cells: Rd − S1d =
+0.167 [0.000, +0.333] (learned gain WITH dynamics) and Rf − S1f = −0.083
[−0.217, +0.050] (learned component under frozen inputs, n.s. harm). A
distribution-matched frozen control for any future run: keep the input
intact (in-distribution latent) and discard predicted motion at the
GEOMETRY stage (hazards held at their t=0 positions for the clearance,
residual ignored) — "Rf2". Not run; would need pre-registration.
(b) Difference-in-differences on block 60–119, paired bootstrap:
(Rd − Rf) − (S1d − S1f) = +0.250 [+0.067, +0.433]. Subject to (a).
(c) Paired outcome decomposition of Rd − Rf (success | collision | timeout):
Week-4b 0–59: +0.150 [−0.02,+0.30] | −0.233 [−0.40,−0.07] | +0.083 [−0.05,+0.22]
Week-4c 60–119: +0.400 [+0.27,+0.53] | −0.283 [−0.42,−0.15] | −0.117 [−0.25,+0.02]
Frozen 1e6+60–119: +0.217 [+0.05,+0.38] | −0.233 [−0.37,−0.08] | +0.017 [−0.13,+0.17]
Analytic S1d − S1f: 0–59 +0.183 | −0.167 | −0.017; 60–119 +0.150 | −0.200 | +0.050.
Reading: the anticipation gain, learned or analytic, is a collision
reduction (every collision CI excludes zero); the timeout effect is
inconsistent in sign and explains the spread of the success differences
across blocks (−0.12 on the block where Rd − Rf was largest). Exploratory;
no per-episode physical covariates (hazard speed, min clearance) are
logged in these files, so a scenario-condition analysis needs the next
runs to log them.

## Week-5 — Training-seed replication of the residual model + distribution-matched frozen control — PRE-REGISTERED 2026-11-09 (user's P0-C / P1-A plan; written before any training or run)

Purpose: show the Week-4b/4c/frozen effect is not a property of one
checkpoint, and separate motion-information value from the OOD confound
found in audit (a). The completed frozen test (1e6+60…119) is NOT reused
for anything; its status and numbers are final.
Training (3 independent runs): scripts/train_residual.py --seed 1 / 2 / 3
(seed 0 = the Week-4b checkpoint; seed changes head initialisation and
data order only); identical data, budget (10 epochs), head-only training,
5 members; checkpoint = best validation loss (held-out training episodes,
dev data only) → ckpt/iwm_op3b_w5_s1, _s2, _s3. No selection on any
evaluation result; all three are evaluated whatever their validation loss.
Evaluation block E1 = dev seeds 2e6+120 … 2e6+179 (60 episodes; never run
before), identical for every cell so that between-seed differences are not
confounded with block differences. Cells: for each training seed Rd, Rf
(input velocities zeroed, as before) and Rf2 (input intact, hazards held at
t=0 in the clearance, residual ignored — the distribution-matched frozen
control); analytic S1d and S1f once. 11 cells × 60 episodes.
Primary metric per training seed: paired Rd − Rf success difference, 20k
paired bootstrap 95% CI, pass = lower bound > 0 (same rule as before).
Secondary, per seed: Rd − Rf2 (motion value without the OOD confound);
Rd − S1d; DiD (Rd − Rf) − (S1d − S1f) and (Rd − Rf2) − (S1d − S1f);
collision / timeout decomposition. Between-seed dispersion of the point
estimates reported as mean and range; episode-level CIs reported per seed;
the three seeds are never pooled into one 180-episode test. Program-level
reading fixed in advance: if ≥ 2 of 3 seeds pass and no seed has a CI
upper bound < 0, the effect is reported as not checkpoint-specific; if
only one passes, the result is reported as a training-stability boundary;
if none passes, the Week-4c/frozen result stands as a single-checkpoint
finding and is labelled so. Nothing is re-run or added after seeing E1.
Not logged by the harness: per-episode hazard speed (constant 0.9 m/s
here) and minimum clearance; a scenario-condition analysis is therefore
out of scope for this round.
Week-5 launch log 2026-11-09: A10 <cloud-instance-ip> became unreachable before
anything of Week-5 ran (nothing partial exists). New A10 <cloud-instance-ip>
(same disk image: ckpt/iwm_op3b_bc, iwm_op3b_w4 and data/ present; no
isaac-venv) — setup_instance.sh started, then ~/ICLR/w5_all.sh chained:
wait for setup → train seeds 1,2,3 (scripts/train_residual.py --seed s →
ckpt/iwm_op3b_w5_s{1,2,3}) → 2-episode Rf2 smoke on scratch block 5e6 →
evaluation on block 2e6+120…179: chain A = s1 then s2 (Rd Rf Rf2), chain B
= s3 (Rd Rf Rf2) then analytic S1d S1f; outputs isaac/results/
diag_week5_s{1,2,3}.json and diag_week5_ref.json. Protocol as
pre-registered above; nothing else changed.
Week-5 interim note 2026-11-10 (before the block is complete; no decision
depends on it): the Rf2 control came out IDENTICAL for training seeds 1
and 3 (0.333 / coll 0.45 / tout 0.22 / gated 0.18) — as it must: Rf2
zeroes the residual and freezes the hazards in the clearance, so it
contains no learned component and is deterministic given the seeds; it is
the analytic frozen instrument evaluated through the residual
controller's code path (S1f on this block should reproduce it, a code
check). Consequence for interpretation (criteria unchanged): Rd − Rf2 is
the value of predicted motion (CV + learned residual) over frozen
geometry WITHOUT the OOD confound; Rf2 − Rf is the OOD penalty of zeroed
inputs acting on the learned pipeline; (Rd − Rf2) − (S1d − S1f) is the
learned residual's gain over analytic CV motion. Rf2 is not a
"learned-model frozen" condition and will not be described as one.
Week-5 interim 2026-11-10: analytic reference on block 120–179: S1d 0.533
(coll 0.17, tout 0.30), S1f 0.367 (coll 0.47). Code-path check: Rf2 (0.333)
did NOT reproduce S1f (0.367) exactly — 2 of 60 episodes differ although
the two are meant to compute the same frozen geometry through the same
selector. Candidate causes: a residual code-path difference not found by
inspection, or run-to-run Isaac non-determinism across separate
processes (Week-2's exact S2d = Fd match was within one process). Logged
as an unresolved 2/60 discrepancy; it does not touch the primary metric
(Rd − Rf, both from the same process per seed) and no rerun follows.
**Week-5 RESULT 2026-11-10** (isaac/results/diag_week5_s{1,2,3}.json,
diag_week5_ref.json; block 2e6+120…179, 60 eps/cell; three independently
trained residual heads ckpt/iwm_op3b_w5_s{1,2,3} (val RMSE@1 s 0.29 m, all
seeds; CV 0.36); checkpoint = best validation epoch (= 10, all); nothing
tuned; analysis scripts/week5_analyze.py):

| training seed | Rd | Rf | Rf2 | Rd − Rf (primary) | wins/losses | verdict |
|---|---|---|---|---|---|---|
| 1 | 0.500 [0.37,0.63] | 0.317 | 0.333 | **+0.183 [+0.067, +0.300]** | 13/2 | PASS |
| 2 | 0.583 [0.45,0.71] | 0.183 | 0.333 | **+0.400 [+0.267, +0.533]** | 26/2 | PASS |
| 3 | 0.533 [0.40,0.66] | 0.217 | 0.333 | **+0.317 [+0.167, +0.467]** | 24/5 | PASS |
| analytic | S1d 0.533 [0.40,0.66] | S1f 0.367 | — | S1d − S1f +0.167 [+0.033, +0.300] | 15/5 | — |

Program-level reading (pre-stated rule): 3 of 3 pass, no CI upper bound
< 0 → the effect is NOT checkpoint-specific. Dispersion: point estimates
mean +0.300, range [+0.183, +0.400], between-training-seed SD 0.109 vs
episode-level SE of a 60-episode mean 0.071 — training-seed variation is
of the same order as episode sampling noise and is reported alongside it;
the three seeds are not pooled.
Secondary (per seed 1 / 2 / 3):
Rd − Rf2 (motion value WITHOUT the OOD confound): +0.167 [+0.02,+0.32] /
+0.250 [+0.08,+0.42] / +0.200 [+0.03,+0.37] — positive and significant in
all three.
Rf2 − Rf (OOD penalty of zeroed inputs on the learned pipeline): +0.017 /
+0.150 [+0.02,+0.28] / +0.117 [−0.05,+0.28] — the penalty exists and is
0–0.15, so Rd − Rf overstates the information value by that much; Rd − Rf2
is the clean estimate.
Rd − S1d: −0.033 / +0.050 / 0.000, all CIs ≈ ±0.18 — no detected
difference to the analytic instrument (not equivalence).
DiD (Rd − Rf2) − (S1d − S1f): 0.000 / +0.083 / +0.033, all n.s. — the
learned residual predictor reproduces the analytic instrument's
anticipation value (+0.17 on this block); there is no evidence that it
exceeds it. The Week-4c DiD of +0.25 computed with Rf was inflated by the
OOD penalty and is superseded by this reading.
Outcome decomposition: every seed's gain is a collision reduction (−0.30 /
−0.52 / −0.33, CIs exclude 0); timeout differences +0.12 / +0.12 / +0.02
(n.s.).
Code-path check: Rf2 identical across seeds (no learned component); Rf2
0.333 vs S1f 0.367 differ in 2/60 episodes (unresolved; different Isaac
processes). Checkpoints pulled to local ckpt/iwm_op3b_w5_s{1,2,3}. A10
<cloud-instance-ip> idle. No further runs.
Supported statements after Weeks 4–5 (kept distinct): (1) state-residual
prediction + analytic geometry yields non-zero closed-loop success where
learned scalar risk yielded 0.00, across one frozen test and three
independent training seeds; (2) predicted motion carries value through the
learned predictor (Rd > Rf2 in 3/3 seeds, frozen Rd > Rf); (3) the learned
predictor matches, and is not shown to exceed, the analytic instrument's
anticipation value. Not claimable: superiority over or equivalence with the
analytic MPC.

## ICAPS 2027 version started 2026-11-10 — paper_icaps/ (AAAI-27 kit; NOT the frozen CVPR paper/)
Structure per the user's three-RQ plan: 1_intro (paradox opening, RQ1–3,
C1–C3), 2_related (metareasoning / closed-loop WM evaluation / residual
MBC positioning; new verified refs budd2024stop, zhai2025worldinworld,
kulathunga2024residual, teng2025residuals, russell1991metareasoning,
dean1988timedependent, zilberstein1996anytime), 3_framework (realized
value of lookahead Eq. 1; instruments; protocol; reproducibility),
4_rq1 (Q1 + Isaac audit table), 5_rq2 (information / compute incl.
imposed-budget table / horizon), 6_rq3 (scalar-risk failure → residual
state → Table with all rounds + ablation validity + analytic comparison),
7_discussion. Local build: tectonic (XeTeX) with \RequirePDFTeX commented
in aaai2027.sty and \pdfinfo disabled — restore both for the pdflatex
submission build (original kept as aaai2027.sty.orig). First build: 8
pages total, references start on page 7 (body ≈ 6.7 pp of the 8 allowed).

## DRAFT (not yet registered) — Experiment A: decision-level counterfactual evaluation (action regret) — written 2026-11-10 for the user's approval before any run

Question: does the ability to select consequentially better actions explain
when additional predictive computation produces closed-loop gains, and does
that advantage survive delayed execution? Positioning: AD-WM (arXiv
2609.30264) studies how a learned latent preserves action-discriminative
information and reports planning-aligned regret; Yu et al. (arXiv
2606.15032) argue for counterfactual-branch evaluation. Neither measures how
physical commitment, hold length and the comparison planner change the
action-level advantage and its closed-loop realisation; that is the claim
space here. No "first" claims.
States: ~200 decision states from FRESH Isaac episodes on a new seed block
(5e6+ep; never used), stratified by pre-set scenario condition (OP3b
evasion and OP4 commitment; hazard present / absent at the decision;
early / late in the episode), sampled by a rule fixed in advance (every
k-th step of behaviour episodes driven by the analytic MPC with
ε-exploration), NOT by model disagreement. Pilot first: 30 states to
verify branch determinism, cost and continuation variance; the formal
sample size is set after the pilot and before the formal run.
Candidate bank: the 7 primitives (held REC_H = 20 steps), identical for
every planner. Ground truth: Isaac branch by deterministic replay
(isaac/replay_branch.py machinery), fixed continuation μ = nominal analytic
MPC, outcome = success within POST_H steps (and collision indicator).
Common random numbers across candidates; if any continuation randomness
is found in the pilot, oracle selection and scoring use INDEPENDENT
continuation draws.
Planners scored at each state: analytic MPC, VO, DWA, reactive (hold-aware
VFH), residual model Rd (Week-4b checkpoint), learned risk head (Week-2
selector). Metrics: action regret Regret(s, π) = max_a Q^μ(s,a) −
Q^μ(s, a_π); agreement with the oracle action; per-state spread of
Q^μ over candidates (how much the choice matters). Secondary: offline
prediction error of Rd vs the risk head on the same states, to test
whether similar prediction error co-exists with different regret.
Delay extension (pre-planned, same machinery, bounded cost): for a fixed
subset of states (those where max_a Q − min_a Q ≥ 0.5), re-evaluate the
same candidate bank after executing the planner's current action for one
and two additional hold periods before branching; report how the oracle
advantage and each planner's regret change with delay. Reported whatever it
shows; no "last recoverable instant" is constructed from it.
Analysis fixed in advance: regret per planner with episode-clustered CIs;
regret difference between planners paired by state; correlation of
per-planner mean regret with the planner's closed-loop success on the same
operating point (6 planners × 2 OPs, descriptive); regret stratified by
condition. Pass/fail is not a success-rate gate but a pre-stated reading:
if planners with similar prediction error differ in regret AND regret
orders closed-loop success, the decision-level diagnostic adds explanatory
information; if regret does not order closed-loop success, that is
reported as the finding.
Cost estimate: one branch ≈ prefix replay + 20 + ≤100 env steps ≈ one
episode (~40 s); 200 states × 7 primitives = 1,400 branches ≈ 16 h on one
instance, ≈ 8 h on two; the delay extension on ~60 states adds ≈ 2 × 420
branches ≈ 9 h on one instance.

## Experiment A — PILOT protocol (registered 2026-11-10 before the run; A10 <cloud-instance-ip>)
Purpose of the pilot (not a result): measure branch determinism, cost per
branch and the spread of candidate outcomes, to size the formal run. Pilot
numbers are NOT reported as findings and the formal sample is drawn from a
different seed range.
Behaviour episodes: OP3b, seeds 5e6+0 … 5e6+9 (never used), analytic MPC
with ε = 0.10 exploration (uniform primitive held for the replan interval).
States: every 4th step logged with (vec, grid, step, hazard-present); 24
states drawn by stratified random sampling, 6 per stratum of {hazard
present at decision, absent} × {step ≤ 32, > 32}, drawn once with seed 0.
Branches: each state × 7 primitives; replay prefix by seed, hold the
primitive REC_H = 20 steps, continue with μ = analytic MPC for POST_H =
100 steps; record collided, reached-goal, steps. Determinism: 6 random
(state, primitive) pairs replayed twice; abort if any outcome differs.
μ-robustness: 6 of the 24 states re-branched with μ = hold-aware reactive
controller. Planner choices at each state recorded for MPC, VO, DWA,
hold-aware reactive, Rd (ckpt iwm_op3b_w4, S1 selector) and the learned
risk head (Week-2 S2 selector); Q^μ(s,a) = 1 − collided; regret computed
offline. Reading rules for sizing: (i) determinism must hold; (ii) if the
within-state spread max_a Q − min_a Q is zero in > 80% of states, the
candidate bank is uninformative and the design is revised before any formal
run; (iii) cost per branch sets the formal N.
Experiment A — protocol corrections adopted 2026-11-10 (user), binding for
the formal pre-registration: (1) the quantity is the fixed-continuation
action regret Regret^μ(s, π) = max_a Q^μ(s, a) − Q^μ(s, a_π); it is not the
realized value of lookahead and the paper tests whether the two are
related, never equates them; every planner is scored on the same 7-primitive
bank (all controllers here emit a primitive from that bank as their first
action; no native action space is used). (2) Delay-conditioned counterfactual
action value: during the delay the robot executes the behaviour trajectory's
recorded actions (one uniform rule for every planner); all planners
re-decide at the same delayed state; the evaluation window (REC_H + POST_H)
is measured from the delayed decision point; conclusions apply only to the
subset of states with candidate-outcome spread ≥ 0.5 and are labelled so;
"actionability window" language only if the data support it. (3) States are
clustered by behaviour episode: stratified sampling across episodes and
scenario conditions, episode id stored, episode-level (or stratum ×
episode) cluster bootstrap for every CI; the sampled states are relative
to the MPC+ε behaviour policy's visitation distribution, not any planner's
own on-policy distribution, and this is stated. (4) Auxiliary metric defined
BEFORE the formal run: fixed-horizon running-minimum safety margin (distance
from the robot to the nearest scan point or tracked hazard over the
window), logged by the pilot from the start; the formal analysis names its
primary (binary collision-free outcome) and auxiliary (margin) metrics in
advance and does not choose between them after seeing results. (5) The
formal run time is re-estimated from the pilot's measured seconds per
branch, including replay; 200 × 7 × 2 continuations ≈ 2,800 branches
before the delay extension.
Jetson full-path latency table (when the device is online): state read +
preprocessing, model inference, geometric evaluation + candidate selection,
transfer/sync, end-to-end p50/p95/p99, and whether 5 / 10 Hz periods are
met; the 26.3 ms forward pass is never presented as the planning period.

## exp_b retrain + K=2@10 Hz 2×2 — PRE-REGISTERED 2026-11-10 (local CPU; written before the run)
The data-matched histories H_A/H_B/H_C (scripts/exp_b_ensemble.py, base
seeds 11/12/13) are regenerated locally with the SAME code, seeds, data
sizes and 20-epoch training as on 2026-10-21 (checkpoints lost with the
instance); the evaluation adds the missing cell family K2_{AB,AC,BC}@10Hz
(replan interval 1) to the existing K1@10/5 Hz, K2@5 Hz, K3@3.3 Hz and
union cells, all on L3, seeds 1e6+ep, n = 300 paired. Reading fixed in
advance for the 2×2 (K ∈ {1,2} × f ∈ {5,10} Hz, same two members): if
K2@10Hz ≤ K1@10Hz within noise, extra predictive computation fails to
improve closed-loop planning even when the hardware could run it inside
the nominal period; if K2@10Hz > K2@5Hz, the Jetson ordering was partly a
freshness penalty. Any discrepancy between the regenerated K=1/K=2@5Hz
cells and the 2026-10-21 numbers is reported as is.
**Experiment A PILOT RESULT 2026-11-10** (isaac/results/exp_a_pilot.json;
OP3b, seeds 5e6+0…9, 21 states from 9 episodes, 147 branches + 6
determinism repeats + 42 μ-reactive branches; NOT findings):
- Determinism 6/6 identical (outcome, steps, final pose within 2 cm).
- Cost 7.7 s per branch (4.7–17.2, grows with prefix length); 147 branches
  in 19 min.
- Candidate-outcome spread (binary collision-free Q under μ = MPC) > 0 in
  15/21 states (hz0_late0 2/6, hz0_late1 5/6, hz1_late0 2/3, hz1_late1 6/6)
  — far above the 20% abort threshold; the bank is informative.
- Stratum "hazard tracked AND early" is nearly empty (3 states): hazards
  enter late in this scene; the formal strata must be redefined.
- Pilot regret under μ = MPC on the 15 spread states (descriptive, n = 15):
  risk head 0.47 > reactive 0.40 > MPC 0.33 = DWA 0.33 > VO 0.27 = Rd 0.27;
  oracle-action rate 0.67 / 0.71 / 0.76 / 0.76 / 0.81 / 0.81. Margin-based
  regret (m): 0.24–0.28, same ordering, small differences.
- μ-robustness: late states agree 7/7 on all three; the three EARLY
  hazard states agree only 3–4/7 — under the reactive continuation the
  slow / stop / rotate primitives end in collision where the MPC
  continuation recovers them. Q^μ is strongly μ-dependent early in an
  episode: the formal design must fix μ and report both.
- Clustering: states per episode 1–5; formal design caps per-episode draws.

## Experiment A — FORMAL protocol — DRAFT 2026-11-10 (for the user's approval; NOT registered)
Operating points: OP3b (evasion) and OP4 (commitment, 2 Hz replan).
Behaviour episodes: analytic MPC + ε = 0.10 on seeds 5e6+100 … 5e6+149
(50 episodes per OP; pilot seeds 5e6+0…9 excluded). States: every 4th
step logged; 200 per OP drawn by stratified random sampling with at most
4 per episode, strata = {hazard tracked at decision} × {decision-time
safety margin < 1.0 m vs ≥ 1.0 m} (the margin replaces "early/late",
which was nearly empty for tracked hazards), 50 per stratum where the pool
allows, shortfalls filled from the largest pool and reported.
Branches: 7 primitives × REC_H 20 + POST_H 100 under TWO continuations,
μ₁ = analytic MPC (primary) and μ₂ = hold-aware reactive (secondary),
both pre-specified; CRN by seed replay (deterministic, verified).
Planners scored: MPC, VO, DWA, reactive, Rd (iwm_op3b_w4), risk head.
Primary metric: binary collision-free Q and Regret^μ₁; auxiliary: margin
regret (m) and Regret^μ₂; all CIs by episode-cluster bootstrap (20k).
Pre-stated readings: (R1) planner ordering by mean Regret^μ₁ on spread
states, with pairwise paired differences; (R2) whether Regret^μ₁ ordering
matches the planners' closed-loop success ordering on the same OP
(descriptive, 6 planners); (R3) Rd vs risk head regret difference as the
decision-level counterpart of the closed-loop gap; (R4) μ-sensitivity:
fraction of states whose oracle set differs between μ₁ and μ₂, by
stratum — reported, not hidden.
Delay extension (Delay-Conditioned Counterfactual Action Value): states
with spread ≥ 0.5 under μ₁; delays of 1 and 2 replan periods (OP3b: 1–2
steps; OP4: 5–10 steps) during which the behaviour trajectory's recorded
actions are executed; all planners re-decide at the delayed state; window
REC_H + POST_H from the delayed point; μ₁ only. Readings: change in oracle
value max_a Q and in each planner's regret with delay; the subset is
labelled as such.
Budget from the pilot (7.7 s/branch): per OP 200 × 7 × 2 = 2,800 branches
≈ 6.0 h; delay extension ≈ 60 states × 7 × 2 delays ≈ 1.8 h; two OPs ≈
15.6 h on one instance, ≈ 8 h on two. Reported whatever it shows; nothing
re-run.

## Experiment A — FORMAL protocol — REGISTERED 2026-11-10 (user-approved with three changes; written and frozen before launch; code isaac/exp_a_formal.py)
Changes from the draft (user): (1) three mutually exclusive strata by
decision-time TRACKED-hazard margin — S0 no tracked dynamic hazard; S1
tracked hazard, margin ≥ 1 m; S2 tracked hazard, margin < 1 m (the 2×2 was
ill-defined when no hazard is tracked); ~67 states per stratum, shortfall
from the largest pool, reported. (2) Goal progress (goal-distance reduction
over the window; full distance on success) recorded and reported as a
secondary metric alongside safety regret and margin. (3) Delay extension
with a common executed action sequence (the behaviour trajectory's recorded
actions), a common time origin (window REC_H + POST_H from the delayed
decision), a pre-registered cap of 50 states, μ₁ only.
Fixed design: OP3b and OP4; seeds 5e6+100…149 per OP (50 behaviour
episodes, MPC + ε = 0.10, pilot seeds excluded); every 4th step pooled;
200 states per OP, at most 4 per episode; bank = 7 primitives held REC_H
= 20, POST_H = 100; continuations μ₁ = analytic MPC (primary), μ₂ =
hold-aware reactive (secondary), both reported; planners MPC, VO, DWA,
reactive, Rd (ckpt/iwm_op3b_w4), risk head (Week-2 S2 selector); CRN by
deterministic replay (pilot: 6/6).
Metrics: primary = binary collision-free Q under μ₁ and Regret^μ₁(s, π);
secondary = Regret^μ₂, margin regret (m), progress regret (m). Statistics:
episode-cluster paired bootstrap (20k), per OP, per stratum.
Pre-registered readings: RQ-A1 planner ordering by mean safety regret with
pairwise paired CIs (spread states, and all states); RQ-A2 directional
agreement of the regret ordering with the planners' independent
closed-loop success ordering on the same OP (descriptive, no strength
assumed); RQ-A3 Rd − risk head paired regret difference on the same states
and bank; RQ-A4 μ-sensitivity: fraction of states whose oracle set differs
between μ₁ and μ₂, by stratum, and rank stability of planners across μ.
Delay (conditional analysis, pre-registered): on spread states (cap 50),
after delays of 1 and 2 replan periods, does the achievable best value
max_a Q^μ₁ fall, and how does each planner's regret move? Reported as an
actionability result only if the oracle value itself falls; relative
regret alone is not sufficient.
Stopping rule: the run completes as specified; no state, planner, metric
or hypothesis is added or removed after results are seen; failed branches
(prefix ends early) are recorded as skipped. Budget (pilot 7.7 s/branch,
20 s conservative): base 2 × 2,800 branches, delay 2 × ≤ 700; two
instances in parallel, OP3b and OP4.
Launch 2026-11-10 (A10 <cloud-instance-ip>): exp_a_formal.py --op 3 →
results/exp_a_op3b.json and --op 4 → results/exp_a_op4.json, two
instances in parallel. Design fact recorded before results: the residual
model Rd (ckpt/iwm_op3b_w4) and the risk head were trained on OP3b data
only; at OP4 (speed cap 1.8, brake 0.8, replan every 5 steps) they are
evaluated out of their training operating point by design (planners fixed
per protocol), and the OP4 reading for the learned planners is labelled
as a transfer condition.
exp_b regeneration note 2026-11-11 (interim, before the 2×2 cells): the
regenerated members do NOT reproduce the 2026-10-21 numbers cell by cell —
MA@10Hz 0.523 → 0.583, MA@5Hz 0.520 → 0.547, MB@10Hz 0.563 → 0.473,
MB@5Hz 0.520 → 0.453 (same seeds and code; CPU training here vs. CUDA
then, and on-policy DAgger collection is not bit-reproducible across
machines). Consequence, fixed now: the K × f 2×2 is read ONLY within the
regenerated set (all four cells from the same two members on the same
seeds); the regenerated and original runs are reported as two independent
realisations of the protocol, never mixed; the member-level spread
(±0.06–0.09) is itself reported as the training-run variability of this
pipeline.
**K × f 2×2 RESULT 2026-11-11** (results/exp_b_ensemble_rerun.json; L3,
seeds 1e6+ep, n = 300 paired; read within the regenerated member set only):

| pair | K1@10Hz (a/b) | K1@5Hz (a/b) | K2@5Hz | K2@10Hz | K2@10 − K2@5 | K2@10 − best K1@10 | K2@10 − mean K1@10 | K2@5 − best K1@10 |
|---|---|---|---|---|---|---|---|---|
| AB | 0.583 / 0.473 | 0.547 / 0.453 | 0.520 | 0.547 | +0.027 [−0.03,+0.08] | −0.037 [−0.10,+0.03] | +0.018 [−0.03,+0.07] | −0.063 [−0.13,+0.01] |
| AC | 0.583 / 0.647 | 0.547 / 0.630 | 0.577 | 0.610 | +0.033 [−0.01,+0.08] | −0.037 [−0.09,+0.02] | −0.005 [−0.05,+0.04] | −0.070 [−0.13,−0.01] |
| BC | 0.473 / 0.647 | 0.453 / 0.630 | 0.657 | 0.687 | +0.030 [−0.02,+0.08] | +0.040 [−0.02,+0.10] | +0.127 [+0.08,+0.18] | +0.010 [−0.05,+0.07] |

Pre-registered readings: (i) K2@10Hz ≤ best single member at 10 Hz within
noise in all three pairs (−0.04, −0.04, +0.04; all CIs span 0): extra
predictive computation does NOT improve closed-loop planning here even
when it runs inside the nominal period; the only significant ensemble gain
is over the MEAN of a weak and a strong member (BC +0.13), i.e. the pair
tracks its better member. (ii) K2@10Hz − K2@5Hz = +0.03 in all three
pairs, CIs including 0: the freshness penalty of halving the rate is small
and consistent in sign. (iii) The original Jetson ordering K2@5Hz >
K1@10Hz is NOT reproduced within this set: K2@5 − best K1@10 = −0.06,
−0.07 [−0.13, −0.01], +0.01. Conclusion for RQ2 (replaces the earlier
wording): under matched data the K-vs-f trade is flat to slightly
negative for K; the earlier +0.12 at K = 2 was a property of that member
set, not of the allocation; what carried it was coverage (union models),
as already found. The hardware-in-the-loop numbers stay as measured and
are presented as one realisation.
**exp_b regeneration — union vs pair RESULT 2026-11-11** (same file; the
data-matched coverage contrast, second realisation): union@10Hz − pair@5Hz
= +0.17 / −0.05 / +0.29 / +0.17 / +0.09 / +0.04 (AB eqepoch / AB eqsteps
/ AC eqepoch / AC eqsteps / BC eqepoch / BC eqsteps); union leads in 5/6
point estimates, 4/6 CIs > 0 (2026-10-21: 6/6, 5/6). Against the pair at
the SAME 10 Hz: +0.15 / −0.07 / +0.26 / +0.14 / +0.06 / +0.01. UABC vs
K3@3.3Hz: 0.00 (eqepoch), +0.18 [+0.11, +0.25] (eqsteps). Reading: the
coverage result replicates in direction (merging data beats ensembling the
same data in 5/6 pairings) but one pairing reverses (AB at equal gradient
steps, −0.05), and the equal-epoch vs equal-steps split is large and
inconsistent across pairings (AB: 0.69 vs 0.47; ABC: 0.64 vs 0.82) —
training budget interacts with the union's size. Paper wording for RQ2
becomes: "merging data beats ensembling it in most pairings of two
realisations (11/12 point estimates, 9/12 intervals), while a second
member at matched data and rate adds nothing over the better member"; the
single-realisation phrasing "6/6, 5/6" is retired. Local CPU run complete;
ckpt/expb and data/expb regenerated locally.
Experiment A — interpretation caveat recorded 2026-11-11 while OP4 was
finishing (design unchanged): the bank holds each primitive REC_H = 20
steps (2 s, inherited from Phase A) before the continuation. At OP4 the
deployed replan hold is 5 steps (0.5 s) and the robot runs at 1.8 m/s, so
a 20-step hold covers 3.6 m blind and Q^μ measures "safe to commit for
2 s", a harsher commitment than the deployed loop. Every planner faces the
same bank, so between-planner regret comparisons (RQ-A1, A3, A4) stand;
the link to closed-loop success (RQ-A2) is weakened at OP4 and this is
reported as a limitation of the bank, not adjusted post hoc. At OP3b the
deployed hold is 1 step (0.1 s), so the same caveat applies there too,
with the robot at 0.6 m/s (1.2 m blind).
**Experiment A — OP4 RESULT (base complete; delay 47/50 at time of
writing; isaac/results/exp_a_op4.json; scripts/exp_a_analyze.py)**
168 states (S0 68 / S1 78 / S2 22, 45 episodes); spread under μ₁ in
164/168. Safety regret, μ₁ = MPC, spread states, episode-cluster 95%:
Rd 0.59 [0.52,0.66] ≈ MPC 0.61 [0.54,0.68] < reactive 0.71 [0.64,0.79] <
VO 0.78 [0.72,0.84] ≈ DWA 0.79 [0.72,0.85] < risk head 0.86 [0.81,0.91].
Paired: Rd − risk head −0.27 [−0.33, −0.20] (47 wins / 3 losses); MPC −
risk head −0.25 [−0.32, −0.19]; Rd − MPC −0.02 [−0.06, +0.02]; VO − MPC
+0.17, DWA − MPC +0.18 (CIs > 0); reactive − MPC +0.10 [+0.01, +0.20].
Same ordering in every stratum (S2 n = 22, wide). Secondary: μ₂ =
reactive gives the IDENTICAL planner order (RQ-A4 rank stability) although
the oracle set differs between μ₁ and μ₂ in 69% of states (S0 0.71, S1
0.65, S2 0.77) — the continuation changes which actions are safe, not
which planner chooses better. Margin regret: same order (Rd 0.22 m … risk
head 0.30 m). Progress regret: MPC 4.6 m ≈ Rd 4.5 m < reactive 5.9 m ≈ VO
6.1 m ≈ DWA 6.1 m < risk head 6.3 m — progress is where the hold-aware
reactive planner's choices (stop/slow) lose, which safety regret alone
does not show; this is the pre-registered secondary doing its job.
RQ-A2 (descriptive): closed-loop success at OP4 (2 Hz) is MPC 0.85 >
naive VFH 0.50 > DWA 0.47 > VO 0.41 > hold-aware VFH 0.08; the regret
order agrees for MPC vs VO/DWA vs risk head, and DISAGREES for the
hold-aware reactive planner, whose moderate safety regret (it picks
primitives that are safe to hold) coexists with the worst closed-loop
success (it freezes) — regret under a competent continuation does not
penalise freezing; progress regret does. Rd and the risk head have no OP4
closed-loop cell (transfer condition).
Delay (47 / 46 of 50 states; spread states have oracle value 1 by
selection): after one replan period (5 steps) the oracle value is 0.957
(change −0.04 [−0.11, 0.00]; 4% of states lose every safe action); after
two periods (10 steps) it is 1.000 (0% lose all). Per-planner regret at
the delayed state: 0.45–0.79 at d = 1, 0.63–0.76 at d = 2, same order.
Pre-registered reading: the oracle value does NOT fall materially within
one to two replan periods at OP4, so NO actionability-window claim is
made from OP4; the delays tested (0.5–1.0 s) are short relative to the
2 s bank hold and the 3.6 m commitment, which is the likely reason and is
stated as such, not tested.
OP4 delay FINAL (50/50 states): d = 1 period (5 steps): oracle value
1.000 → 0.960, change −0.040 [−0.096, 0.000], 4% of states with no safe
action; d = 2 periods (10 steps): 1.000 → 1.000, 0%. Per-planner regret at
the delayed state (d = 1): Rd 0.48, MPC 0.52, reactive 0.56, DWA 0.68, VO
0.70, risk head 0.80 — same order as at the base state. OP4 run complete
(results/exp_a_op4.json pulled locally). OP3b at base 104/200, branches
up to 33 s where prefixes are long (t ≈ 750); expected several more hours.
2026-11-11: the A10 rebooted (uptime 12 min when checked) and killed the
OP3b run at base 179/200; results were saved incrementally. Relaunched
with the same command — exp_a_formal.py resumes from the saved file
(completed states skipped, same seeds and prefixes, deterministic
replay), so the remaining 21 base states and the delay stage continue
under the registered protocol. Pre-resume snapshot kept as
results/exp_a_op3b.before_resume.json.
**Experiment A — OP3b RESULT 2026-11-11** (isaac/results/exp_a_op3b.json,
resumed after the reboot; 200 states S0 68 / S1 78 / S2 54 from 50
episodes; spread under μ₁ in 160/200):
Safety regret, μ₁, spread states (episode-cluster 95%): Rd 0.16
[0.10,0.22] ≈ MPC 0.17 [0.11,0.23] ≈ VO 0.19 ≈ DWA 0.20 ≈ reactive 0.22
[0.15,0.29] ≪ risk head 0.46 [0.37,0.56]. Paired vs MPC: Rd −0.01
[−0.04,+0.02]; VO +0.02, DWA +0.03, reactive +0.05 [−0.03,+0.13] — all
include zero. RQ-A3: Rd − risk head −0.31 [−0.41, −0.21], 55 wins / 6
losses; MPC − risk head −0.29. By stratum the same picture (S1: Rd − risk
head −0.44, 28/0). μ₂ = reactive: risk head still last (0.49 vs
0.28–0.31 for all others); the order among the five non-risk-head
planners changes (reactive first, Rd fifth) but all five are within
noise. RQ-A4: oracle set differs between μ₁ and μ₂ in 57% of states (S0
0.75, S1 0.50, S2 0.46); the only μ-robust ranking fact is "risk head
last". Margin regret: Rd 0.16 m = MPC 0.16 m < VO/DWA/reactive 0.21 m <
risk head 0.25 m (VO/DWA/reactive − MPC +0.05, CIs > 0 — the margin
metric does separate the analytic planners from the MPC where the binary
metric cannot). Progress regret: no separation except the risk head
(+0.33–0.36 m worse).
RQ-A2 at OP3b (descriptive): closed-loop MPC − reactive is +0.20 to
+0.25 at this OP, Rd ≈ MPC, risk head 0.00; the per-decision regret gap
reactive − MPC is +0.05 (n.s.) while Rd ≈ MPC and risk head ≫ both match.
Decision-level regret resolves the learned-representation contrast and
Rd ≈ MPC, but under-resolves the analytic planners' closed-loop
differences, which accumulate over many decisions rather than showing in
a single 2-s commitment.
Delay (50 spread states): d = 1 step: oracle value 1.000 → 1.000; d = 2
steps: 1.000 → 0.980 (−0.02 [−0.07, 0.00]; 2% lose every safe action);
planner regret at the delayed state unchanged in order. NO actionability
claim at OP3b either; the tested delays (0.1–0.2 s) are far shorter than
the 2-s bank hold.

**Experiment A — overall reading (both OPs, pre-registered RQ-A1…A4):**
(A1) a decision-level ordering exists at both OPs; it is sharp for the
learned scalar-risk planner (worst by 0.25–0.31, 47/3 and 55/6) and
places the residual-state planner with the analytic MPC (−0.02 / −0.01,
CIs span 0); among analytic planners it is resolved at OP4 (VO/DWA worse
than MPC by +0.17, reactive by +0.10) and not at OP3b. (A2) regret order
agrees with closed-loop order for MPC vs VO/DWA vs risk head at OP4 and
for MPC ≈ Rd ≫ risk head at both OPs; it disagrees for the hold-aware
reactive planner at OP4 (moderate safety regret, worst closed loop:
regret under a competent continuation does not penalise freezing;
progress regret does) and under-resolves the analytic planners at OP3b.
(A3) Rd beats the risk head on the same states and bank at both OPs with
intervals far from zero — the decision-level counterpart of the 0.00 vs
0.42–0.60 closed-loop gap. (A4) the continuation changes which actions
are safe in 57–69% of states but not the risk-head-last ranking; finer
rankings are μ-sensitive at OP3b. Delay: no fall in achievable value
within 1–2 replan periods at either OP → no actionability-window claim
is made; the negative is reported with the bank-hold caveat. Paper use:
RQ3 gains a decision-level mechanism; the delay result goes to the
limitations as a tested-and-not-found effect. A10 idle after this run.
2026-11-11 (user decision): experiment line CLOSED. Experiment A enters the
ICAPS paper as one two-OP regret figure (paper_icaps/fig/fig_regret.py →
fig_regret.pdf) plus one paragraph in RQ3 (decision-level evidence,
continuation sensitivity, both negatives); the delay hypothesis is stated
in the Discussion as tested-and-not-found. exp_b compute × frequency 2×2
already integrated in RQ2. No further runs; A10 to be terminated by the
user. Acceptance estimate unchanged by Experiment A (mechanism and
evaluation rigour improved; delay hypothesis not supported).

## ICAPS draft — P0/P1 checklist applied 2026-11-12 (paper_icaps/)
P0 all applied: no "matches the analytic planner" anywhere (held-out has
no S1 cell; dev non-significance ≠ equivalence); "three independently
trained residual heads on a shared frozen latent ensemble"; Rf2 no longer
"bounds the OOD penalty" (the two contrasts cannot separate OOD damage
from the residual's contribution; both reported, neither decomposition
claimed); residual = representation-and-evaluation intervention, not an
algorithm; Experiment A: 20-step (2 s) bank hold vs 0.1/0.5 s deployed
replan stated, regret = diagnostic not deployed single-step regret;
multiple comparisons: confirmatory vs exploratory families listed in the
Framework, intervals unadjusted, Holm sensitivity over the six
confirmatory Rd−Rf tests (bootstrap p: 0.081 / <1e-4 / 0.011 / 0.0023 /
<1e-4 / 1e-4 → Holm-adjusted 0.081 / <1e-4 / 0.022 / 0.0069 / <1e-4 /
0.0003: five significant, the first dev test not — same reading as the
pre-registered rules); abstract/conclusion: 10 Hz gain disappears only
against hold-aware reactive and DWA; no "reaches analytic level".
P1 applied: fig:learned (b) caption = recoverability at selected
divergence states; regret figure caption "not distinguishable from";
evaluation summary table (Table 4, 6 rows, C/E status + limit);
safety–progress trade-off explained (progress = goal-distance reduction
over the window; a planner can be safe by not moving); AD-WM / residual
MPC differentiation in RQ3 and Related Work. P1 NOT done (need new runs
or figure work): 0.38 m clearance-threshold sensitivity on fresh seeds
(would need pre-registration + an instance), candidate-set sensitivity,
Fig. 1 redesign to prediction → action evaluation → closed loop. P2 not
done: belief-staleness causal test; Jetson end-to-end latency audit (the
paper states the forward-pass-only limitation).
Build: 10 pages; body ends on page 8 (Conclusion), references pages
9–10; RQ2 information and horizon paragraphs compressed to make room
(angle sweep, depth-camera test and horizon matrix referred to the
supplement).
ICAPS draft 2026-11-12 (later): Fig. 1 regenerated with a bottom strip
(1 Prediction → 2 Action evaluation → 3 Closed-loop execution, "the three
levels can disagree … (Sec. 6)"; realized-value definition line above the
panels; printed at 0.78\textwidth); Fig. 6(b) in-figure title changed to
"Recoverability at selected divergence states"; regret figure at
0.92\columnwidth. To keep the body on 8 pages: RQ1 (three passages),
Framework reproducibility, Discussion (overview, limits, conclusion)
compressed; threshold/bank sensitivity listed as untested in Limits.
Build: 9 pages, page 9 begins with References (over-length rule met).
ICAPS draft 2026-11-12 (third pass, advisor's Figure-1 review): NEW
Figure 1 = paper_icaps/fig/fig1_levels.py → fig1_levels.pdf (A prediction
with two prediction–evaluation interfaces feeding one action bank; B
action selection = one empirical contrast, OP3b μ₁ regret residual 0.16 /
MPC 0.17 / scalar 0.46 with cluster CIs; C closed-loop timelines; gap 1 /
gap 2 callouts; evaluation-conditions strip; no C≈K·f element), printed
at 0.84\textwidth with the advisor's caption. Text fixes: Related Work
attribution sentence → joint prediction–evaluation interface; Wei et al.
2026 (arXiv 2609.33030, decision sufficiency) added and distinguished;
Rf2 sentence no longer claims the OOD decomposition; Holm paragraph now
states the p-value method (two-sided same-seed paired bootstrap, 200k
resamples); Experiment A states 200 (OP3b) / 168 (OP4) states; "hold
length" → "decision delay, fixed 20-step hold"; abstract/RQ1 no longer
call VO/DWA "reactive"; Fig. 2 caption reduced to protocol only. To stay
on 8 pages: Intro, Discussion overview/limits/conclusion compressed; the
actionability sentence now lives in Limits. Build: 9 pages, page 9 =
References only.

## Experiment B — evaluation-protocol fidelity — PILOT protocol DRAFT 2026-11-13 (user's plan; written before any run; needs an Isaac instance)

Question: does the evaluation protocol (action hold, continuation policy,
outcome metric) change which planners appear better, and which protocol
agrees with executed closed-loop performance? Design 2 × 2 × 2 on the
SAME Experiment A decision states (200 OP3b, 168 OP4; chosen lists and
behaviour prefixes already saved; planner choices already recorded, so
no planner is re-run): hold ∈ {native = deployed replan interval (OP3b
1 step, OP4 5 steps), 20 steps} × continuation ∈ {μ₁ MPC, μ₂ reactive} ×
outcome ∈ {collision-free, progress (goal-distance reduction; collision
scored below every non-collision)}; FIXED 120-step window from the
decision (hold + continuation = 120) for every arm. The 20-step arm is
Experiment A itself (already both μ, both outcomes); only the native-hold
arm is new: 368 states × 7 × 2 μ = 5,152 branches (≈ 11 h one instance).
Code: isaac/exp_b_native.py (reuses exp_a_formal.branch).
Pilot: first 20 chosen states per OP (pre-registered order), native hold,
both μ. Reading rules for sizing: candidate spread under native hold
must be > 0 in ≥ 20% of states (with a 1-step hold most of the outcome
is the continuation's, so spread may collapse — that is itself a
protocol finding and would be reported); cost per branch.
Pre-registered primary outcomes for the formal run (ALL sampled states,
not only spread states; spread-only as secondary): (1) planner ranking
agreement with the independent closed-loop success ordering on the same
OP, Kendall's τ over the planners that have closed-loop cells (OP4: MPC,
VO, DWA, hold-aware reactive = 4; OP3b: MPC, reactive, plus Rd and the
risk head via their 0.42–0.60 / 0.00 cells) — reported with the caveat
that 4–6 items give τ little resolution; (2) pairwise paired regret
differences (Rd−risk head, Rd−MPC, VO−MPC, DWA−MPC, reactive−MPC) per
protocol arm with episode-cluster CIs; (3) safety–progress mismatch:
planners whose rank improves by ≥ 2 positions when the outcome switches
from collision-free to progress, per arm. Exploration on the existing
2-s data is allowed now; the native-hold formal run and any confirmation
of a protocol-sensitivity claim happen on the pre-registered states
only, with the rules above frozen before launch.
Experiment C (residual-on vs residual-off) ALREADY EXISTS in the Week-5
cells: S1d = constant-velocity extrapolation + analytic clearance + S1
selector; Rd = the same with the learned residual added to the
extrapolated hazard positions; same seeds, same selector, same bank.
Rd − S1d = −0.03 / +0.05 / 0.00 (three heads, all n.s.) on block 60–119
(and Rd − S1d = +0.17 [0.00, +0.33] on block 120–179 for ckpt 0): the
residual adds no detected value over CV at constant-velocity hazards —
reported as such in RQ3. Accelerating/turning-hazard variants would need
environment changes and retraining and are out of scope this cycle.
Exploratory (existing 2-s data, ALL states, before any Experiment B run;
not a result): planner order by mean regret under the four 2-s protocol
arms. OP4: identical order under all four (Rd, MPC, reactive, VO, DWA,
risk head); the hold-aware reactive planner sits 3rd under every arm
while it is LAST in closed loop (0.08), so Kendall τ vs the 4-planner
closed-loop order is 0.00 / 0.00 / +0.20 / 0.00 — switching to the
progress outcome does NOT repair it at the all-states level (VO/DWA lose
progress too). OP3b: the order among the top five changes with μ and
outcome (collision/μ₁: Rd, MPC, VO, DWA, reactive; progress/μ₁: VO, DWA,
Rd, MPC, reactive; collision/μ₂: reactive first) while the risk head is
last in all four. Pre-stated hypothesis for the native-hold arm (written
now): the 20-step hold neutralises the behaviour that makes the
hold-aware reactive planner fail in closed loop (freezing inside
crossing traffic across many short decisions); under the native hold its
regret should rise relative to MPC/VO/DWA and the OP4 τ should increase.
If it does not, the mis-ordering is not a hold artefact and is reported
as a limit of single-decision regret irrespective of protocol.
Experiment B PILOT registered and launched 2026-11-13 (A10 <cloud-instance-ip>,
chained after Isaac setup): isaac/exp_b_native.py --limit 20 on each OP
(first 20 chosen states in the pre-registered Experiment A order; native
hold OP3b 1 step / OP4 5 steps; 120-step window; both continuations) →
results/exp_b_op{3b,4}_native_pilot.json. Reading rules as drafted above
(spread ≥ 20% of states; cost per branch). Pilot numbers are not results.
**Experiment B PILOT RESULT 2026-11-13** (results/exp_b_op{3b,4}_native_pilot.json; first 20
chosen states per OP — all stratum S0 because the chosen list is ordered by stratum; not
results): cost 1.6–9.4 s/branch (mean ≈ 4 s). Candidate spread under μ₁ (MPC continuation):
OP4 (5-step hold) 14/20 = 70% → passes the 20% rule; OP3b (1-step hold) 1/20 = 5% → fails:
with a 0.1 s commitment the outcome belongs to the continuation (μ₁ recovers every primitive
in 18/20 states; μ₂ differs, e.g. all-collide at 3 states where μ₁ is all-safe). Per the
pre-registered rule this is itself a protocol finding, reported as such.
**Experiment B FORMAL — REGISTERED 2026-11-13 before launch:** native-hold arm on ALL
Experiment A states of BOTH OPs (OP4 168, OP3b 200; both continuations; 120-step window;
isaac/exp_b_native.py). Pre-stated readings: OP4 — the three primary outcomes drafted above
(τ vs closed-loop over MPC/VO/DWA/reactive; pairwise paired regret with episode-cluster CIs;
safety–progress mismatch), hypothesis H-B1: under the native hold the hold-aware reactive
planner's regret rises relative to MPC/VO/DWA and τ increases vs the 2-s arm. OP3b — primary
outcome is the fraction of states with any candidate spread under each μ (expected ≈ 0.05 under
μ₁); if < 0.20, the OP3b native arm is reported as uninformative about planner choice and NO
planner ranking is read from it; the 2-s arm remains the only OP3b decision-level evidence.
No other analysis is added after results. Budget ≈ 168×14×3.5 s + 200×14×4.5 s ≈ 6 h total,
two instances in parallel.
**Experiment B — OP4 RESULT 2026-11-14** (isaac/results/exp_b_op4_native.json; scripts/exp_b_analyze.py;
168 states, same states/choices as Experiment A; ALL states primary):
Kendall τ of the regret order vs the closed-loop success order (MPC 0.85 > DWA 0.47 > VO 0.41 >
hold-aware reactive 0.08; k = 4):
| arm | μ₁ MPC, collision | μ₁ MPC, progress | μ₂ reactive, collision | μ₂ reactive, progress |
|---|---|---|---|---|
| 2-s hold (Exp. A) | 0.00 | 0.00 | +0.20 | 0.00 |
| native 5-step hold | **+0.67** | 0.00 | **+1.00** | +0.67 |
Order under native/μ₁/collision: MPC 0.18 < VO 0.20 = DWA 0.20 < Rd 0.20 < reactive 0.25 < risk head
0.27; the hold-aware reactive planner drops from 3rd (2-s arm, every protocol) to 5th, reactive − MPC
+0.065 [0.000, +0.139] → **H-B1 confirmed**: the 20-step hold hides the freezing behaviour that makes
it fail in closed loop. Spread 70% (vs 98% at 2 s); absolute regrets fall from 0.58–0.84 to 0.18–0.27,
so planner differences shrink: Rd − risk head −0.065 [−0.124, −0.006] (still < 0; was −0.26); Rd − MPC
+0.018 [0.000, +0.041] (Rd marginally worse at the native hold; was −0.02); VO/DWA − MPC +0.01/+0.02
n.s. (was +0.17). Outcome metric: the progress outcome does NOT improve agreement under the native
hold (τ 0.00 under μ₁: VO/DWA edge MPC on progress, MPC rank 1→3) and only pairs reactive below MPC
at the 2-s hold without moving it below VO/DWA — CORRECTS the Exp. A sentence that progress regret
"does" fix the reactive mis-ordering: it penalises reactive vs MPC (+1.27 m, CI > 0) but does not
reorder it; the hold does. Continuation: ordering agreement is higher under μ₂ at the native hold
(τ 1.00) than under μ₁ (0.67, VO/DWA swapped). Reading: at OP4 the action hold is the protocol
choice that decides whether single-decision regret agrees with closed-loop ranking of the analytic
planners; learned-vs-scalar ordering (risk head last) is protocol-invariant across all 8 arms. Rd and
risk head are transfer-condition planners at OP4 with no closed-loop cell (excluded from τ).
ICAPS draft 2026-11-14: Experiment B (OP4) integrated — RQ3 "decision-level" paragraph
rewritten around protocol sensitivity (2-s vs native hold, both μ, both outcomes; H-B1
confirmed; progress outcome does NOT repair the mis-ordering, the hold does; learned
ordering protocol-invariant); new Table "Protocol sensitivity" (τ over 8 arms); Conclusion
names evaluation protocol as a factor. Trims to stay on 8 pages: RQ3 §1 details, Related
Work planners sentence, RQ2 compute/information clauses, abstract phrases, Limits, regret
figure at 0.74\columnwidth. Build: 9 pages, body ends p8, p9 = References only. OP3b
native arm still running; pre-stated to be read only as the spread fraction.
**Experiment B — OP3b RESULT 2026-11-14** (isaac/results/exp_b_op3b_native.json; 200 states,
1-step native hold, 120-step window): candidate spread on the collision outcome 0.15 (μ₁) /
0.18 (μ₂) — below the pre-registered 0.20 threshold → the OP3b native-hold arm is
UNINFORMATIVE about planner choice and no planner ranking is read from it (as pre-stated).
Exploratory note only (not a result, ledger-only): the progress outcome retains spread
(0.92 / 0.80) but its ordering flips with the continuation (τ +0.60 under μ₁, −0.60 under
μ₂), which is consistent with "a 0.1-s commitment leaves the outcome to the continuation"
and is not read further. Experiment B closed. Paper: one sentence in RQ3. A10
<cloud-instance-ip> idle → user to terminate.
**Experiment B — post-hoc uncertainty on τ (registered 2026-11-14 before computing):** reviewer
request. On the OP4 data (both holds, both μ, both outcomes, ALL states), episode-cluster
bootstrap (20k) of the mean-regret vector over the four analytic planners → distribution of
Kendall τ (same (c−d)/(c+d) estimator, ties dropped) vs the fixed closed-loop order, plus the
per-pair concordance frequency (6 pairs). Purely descriptive: no new hypothesis, no new
decision rule; reported as intervals / stability next to the point τ. Also records the
correction that the 2-s/μ₂/collision arm has τ = +0.20 (VO = DWA tie, 1 concordant net pair),
not 0.00 as one RQ3 sentence said; Table "Protocol sensitivity" was already correct.
scripts/exp_b_tau_boot.py.
**Experiment B — τ uncertainty RESULT 2026-11-14** (scripts/exp_b_tau_boot.py → isaac/results/exp_b_tau_boot_op4.txt;
OP4, ALL 168 states, 45 episode clusters, 20k resamples, four analytic planners, CL order MPC > DWA > VO > reactive):
| arm | τ point [95% CI] | P(reactive last) | P(MPC first) |
|---|---|---|---|
| 2-s, μ₁, collision | 0.00 [0.00, 0.33] | 0.01 | 0.98 |
| 2-s, μ₁, progress | 0.00 [0.00, 0.33] | 0.02 | 0.99 |
| 2-s, μ₂, collision | +0.20 [0.00, 0.33] | 0.00 | 0.98 |
| 2-s, μ₂, progress | 0.00 [0.00, 1.00] | 0.09 | 1.00 |
| native, μ₁, collision | +0.67 [0.00, 1.00] | **0.90** | 0.62 |
| native, μ₁, progress | 0.00 [0.00, 1.00] | 0.96 | 0.34 |
| native, μ₂, collision | +1.00 [−0.20, 1.00] | 0.65 | 0.83 |
| native, μ₂, progress | +0.67 [−0.33, 1.00] | 0.71 | 0.87 |
Reading: τ over four items has coarse resolution and its intervals are wide (native-hold CIs span 0 to 1);
the stable content is pairwise: the 2-s hold ranks the freezing hold-aware reactive planner above at least
one of VO/DWA in 91–100% of resamples under every arm, the native hold ranks it last in 90–96% (μ₁) and
65–71% (μ₂); MPC vs VO/DWA is NOT resolved at the native hold (MPC first in 34–87%), VO vs DWA never.
A τ of 1.00 = six pairwise point orders agree, not that the protocol separates the planners. 2-s/μ₂/collision
τ is +0.20 (VO = DWA tie), correcting the RQ3 sentence "0.00 under every continuation and outcome".
ICAPS draft 2026-11-14 (advisor P0/P1 on main(20261114-050115).pdf): RQ3 protocol paragraph rewritten with
the τ range 0.00–0.20 at 2 s, scope (four analytic planners), interval/stability numbers, the "τ = 1.00 ≠
separation" caveat, OP3b verdict tied to the pre-registered 20% threshold ("under this protocol", no theory
of short holds), and the fidelity-vs-discriminability tension; Table "Protocol sensitivity" now has τ with
cluster-bootstrap CIs plus a P(reactive last) block; abstract last sentences and C3 restated as
execution-protocol fidelity vs discriminability (advisor wording, "observed", no general rule); Fig 1 panel B
adds the OP4 two-hold contrast (P(freezing planner last), filled μ₁ / hollow μ₂) next to the 2-s regret bars;
Table "Evaluation summary" gains an "RQ3 protocol" row; Limits adds the four-planner / coarse-τ / threshold
caveat; Conclusion restated. Page budget: merged Related Work residual paragraph into the imperfect-models
paragraph, dropped the Discussion "add up to" paragraph (Conclusion carries it), trimmed RQ1/RQ2/RQ3/
framework sentences, regret figure 0.64\columnwidth, Fig 1 0.80\textwidth. No experiment run.
ICAPS 2026-11-14 (supplement + correction): candidate bank is 7 × 7 = 49 two-phase sequences
(src/drwm/controller.py candidate_sequences, reobserve dropped; per-candidate arrays in
diag_week4b_offline.json have length 49); the main text said "48" in two places (framework,
RQ3) — corrected to 49; earlier ledger entries that say 48 are left as written. New
paper_icaps/supp.tex organised S1 apparatus / S2 RQ1 / S3 RQ2 / S4 RQ3 / S5 evaluation-protocol
and statistical audit (Experiment A/B sampling, continuations, holds, bootstrap, stopping rules,
full OP4 8-arm table, τ bootstrap table, OP3b table) / S6 pre-registrations / S7 reproduction
(hardware-software table, seed-block table). Numbers transcribed from this ledger and from
paper/supp.tex (CVPR version); no new experiment.
ICAPS 2026-11-14 — pre-submission audit: (1) supplement paper_icaps/supp.tex builds (tectonic, 12 pp,
all tables scaled to column/page width, apparatus figure in S1). (2) Anonymity: no name/e-mail/home
path in main.tex, supp.tex, sec/*.tex, main.bib, fig/*.py; PDF metadata Creator=tectonic, no Author;
figure PDFs carry no Author; no URLs in the text; the ledger carries no names but 13 lines with Lambda
instance IPs (scrub or keep at release — user's call); results/week4_decode_offline{,_v2}.json had
absolute home paths in a "path" field → replaced by repo-relative paths (numbers untouched).
(3) Fonts: main.pdf and supp.pdf have every font embedded, no Type 3 (32 CID + 14 Type 1 in main).
(4) pdflatex is NOT installed locally (tectonic/XeTeX only); the submission build with the unmodified
aaai2027.sty (\RequirePDFTeX, \pdfinfo) needs BasicTeX (brew cask, sudo) or Overleaf — pending, user.
(5) Independent mock review requested from a fresh reviewer agent on the pdftotext dumps.
ICAPS 2026-11-14 — independent mock review (fresh agent on the pdftotext dumps; saved as
paper_icaps/review_mock_2026-11-14.md): weak reject; soundness 2 / novelty 2 / significance 2 /
clarity 2 / reproducibility 3. Applied now (wording/consistency only, no new numbers): abstract 52→76
configurations and "under every protocol tested"→"in every informative protocol arm"; intro
"every confirmatory test is pre-registered"; framework confirmatory list now includes the Isaac
OP predictions/audit and H-B1, "each held-out sub-block serves one test", Jetson MAXN_SUPER noted;
RQ1 low-low "+0.10 at the boundary; +0.22 estimated-velocity" and the MPC's own 0.72→0.92 rise
under the hold stated as un-ablated; RQ2 87° "neither planner succeeds", 180° interval includes
zero without rotate-to-look, "no learned configuration clears 0.81" corrected (union up to 0.87,
HIL K=2 0.83 do), 11/12 = pairing×budget, label effect reverses at brake 0.6; RQ3 fine-tuning
labels named as the analytic clearance predicate (= the learned-scalar-critic control the
reviewer asked for), OP3b closed-loop reference = MPC−reactive +0.20 only; rank statistic renamed
γ (Goodman–Kruskal; = Kendall τ without ties) in text, Table 4, Table 5, supplement; Limits: HIL
latency covers the on-device decision, sensor-to-actuation path not audited; Conclusion:
"non-zero held-out success and a dynamic-input effect replicated across training seeds", OP3b
"on the pre-registered collision outcome"; Related Work positions against Kakade & Langford 2002,
Tallec et al. 2019, Lambert et al. 2020, Philion et al. 2020, Ivanovic & Pavone 2022.
Supplement: 2D MPC horizon is 15 (not 10); DWA/VO tables = 100-episode instrument reruns vs the
200-episode main grid; allocation table L3 row = 200-episode run of the main 0.73/0.81/0.80 cells;
seed-block table clarified. NOT done (needs runs or user decision): learned scalar-critic control
on fresh seeds beyond the Week-3 rounds, hold sweep / third OP varying only the hold, on-policy
state sampling, MPC-under-hold ablation, size-matched union, external ledger timestamping.
Theory check for the advisor's propositions (offline, existing branches): Prop 1 bound E[D] holds
but is loose 4–8× (OP3b native 0.155/0.185 vs observed max diff 0.02); recast as minimum
detectable effect (≈31 informative states → MDE ≈ 0.36 among them / 0.055 overall); Prop 2 is
vacuous with binary outcomes (ε = 0.94/0.97, 2ε > 1; pair margin shifts 0.26–0.40 do not predict
which pairs flip); Prop 3 = performance-difference lemma (cite, not claim). Pending user decision.
ICAPS 2026-11-14 (after review-driven edits): main.pdf back to 9 pages, body ends p8, p9 = References
only; cuts to pay for the added related-work positioning and RQ1/RQ2 qualifications: RQ2 horizon
paragraph compressed (full matrix in supplement), Related Work metareasoning sentence, RQ3 section
intro and "what is established" sentence, intro "predict accurately … still fail" sentence,
Table 5 "RQ1 mechanism" row (VO r = 0.92 stays in RQ1 text), Conclusion last sentence ("none of
this is a theorem"), Limits seed-block sentence, Fig 1 0.68\textwidth, regret figure
0.52\columnwidth, Table 5 scaled. supp.pdf 12 pages. Open for the user: theory paragraph (PDL
conditions + MDE) yes/no; reviewer-requested experiments; pdflatex submission build.
ICAPS 2026-11-14 final state of the day: main.pdf 10 pages = body ends p8 (Conclusion), References
pp. 9–10 (one entry on p10); Table 5 rebuilt as three readable columns (limits moved to the text);
all fonts embedded; no identity strings. supp.pdf 12 pages. Mock-review items needing experiments
or a user decision remain open (see entry above).

## 2026-11-14 (late) — official-kit build of the ICAPS draft
- BasicTeX 2026 installed by user; cleveref, newtx, placeins, tex-gyre, courier, helvetic, times, symbol, zapfding added via `tlmgr --usermode` (no sudo). aaai2027.sty restored to the official file (identical to aaai2027.sty.orig); `\pdfinfo` re-enabled in main.tex/supp.tex. Tectonic variant kept as aaai2027.sty.tectonic.
- pdflatex+bibtex: main.pdf 10 pages (body ends p8 in Conclusion, References pp. 9–10), 0 errors, 0 undefined refs/cites, 1 overfull box (4.5 pt); supp.pdf 12 pages, 0 errors, 0 undefined. All fonts embedded, no Type 3; Info dict has no author/title (submission mode makes `\pdfinfo` a no-op, so TemplateVersion is absent by design); no identity strings or IPs in either PDF ("Wang" occurs only in the TD-MPC2 citation).
- Supplement tables/figures now numbered S1–S24 / S1 (`\thetable`, `\thefigure` prefixed). Reproducibility paragraph (sec/3_framework.tex) now points to the supplementary material; page budget unchanged.
- Submission candidates copied to paper_icaps/submission/{main,supp}.pdf; build recipe in paper_icaps/build_pdflatex/BUILD.md.

## 2026-11-15 — advisor's three low-cost edits (after comparing the two mock reviews)
- Abstract ends on C3 as "two opposite evaluation failures": extended 2-s hold ranks the freezing planner last in 0–9% of resamples vs 65–96% at the deployed hold (OP4); deployment-matched hold separates candidates in only 15–18% of states at OP3b. Same framing in C3 (intro) and Conclusion ("distort the comparison … or fail to discriminate even when deployment-matched").
- Non-isolated findings reworded as observed changes: MPC 0.72→0.92 under hold ("difference of two movements", no mechanism); recency ("no intervention varied observation latency at a fixed field of view"); compute coverage ("in these data", "on this evidence", union vs pair matched in data not parameters); R_f2 already claimed no decomposition.
- Table 5 rebuilt as one job: per RQ, what the evidence changed about planning evaluation (no sample column; numbers in text/supplement).
- Trims to keep body on p8: shorter RQ3 protocol paragraph, Conclusion, Limits (delay sentence removed, duplicates RQ3), abstract RQ3 sentence. Official-kit pdflatex build: 9 pages (pdfinfo), body ends p8 with References beginning on p8 and ending p9, 0 errors/undefined; submission/main.pdf refreshed. supp.pdf unchanged.

## 2026-11-16 — pre-registration: joint uncertainty of closed-loop order and regret order (OP4, post-hoc, descriptive)
Motivation: mock review notes the closed-loop reference order itself (MPC 0.85 > DWA 0.47 > VO 0.41 > hold-aware VFH 0.08, 100 episodes each) is estimated, and DWA/VO differ by 6/100. Analysis, fixed before running: for each of the 8 OP4 protocol arms, B=20k joint resamples: (i) closed-loop outcomes resampled by episode index (index-paired across the four cells, 100 draws with replacement from results/isaac_q1_op4_A_{hold,dwa,vo}.json); (ii) regret vector resampled by episode cluster as in exp_b_tau_boot.py. Report per arm: γ of regret order vs the resampled closed-loop order (mean, 95% interval, P(γ>0)); per-pair concordance under joint resampling, with the reactive–MPC pair as the focal comparison; P(reactive last) in closed loop alone, in regret alone, and jointly; closed-loop-only pairwise order probabilities. No threshold, no claim beyond description; the fixed-order γ in Table 4 is retained. Script scripts/exp_b_joint_boot.py; output isaac/results/exp_b_joint_boot_op4.txt.
Result (2026-11-16, scripts/exp_b_joint_boot.py, B=20k, seed 0; isaac/results/exp_b_joint_boot_op4.txt): closed-loop-only resampling: P(reactive last)=1.00; P(MPC first)=1.00; P(DWA>VO)=0.86. Joint γ (regret order vs resampled closed-loop order), mean [95%]: 2s μ1 coll +0.14 [0,+0.33] P(γ>0) 0.47; 2s μ1 prog +0.13 [0,+0.33] 0.37; 2s μ2 coll +0.18 [0,+0.33] 0.65; 2s μ2 prog +0.21 [0,+1.00] 0.55; native μ1 coll +0.61 [0,+1.00] 0.89; native μ1 prog +0.40 [0,+1.00] 0.70; native μ2 coll +0.71 [−0.20,+1.00] 0.91; native μ2 prog +0.58 [−0.33,+1.00] 0.81. P(reactive last) regret/closed-loop/both: 2s 0.01/1.00/0.01, 0.02/1.00/0.02, 0.00/1.00/0.00, 0.09/1.00/0.09; native 0.91/1.00/0.91, 0.96/1.00/0.96, 0.65/1.00/0.65, 0.71/1.00/0.71. Joint pair concordance: mpc~reactive 0.98/1.00/0.98/1.00 (2s) and 0.97/0.97/0.91/0.93 (native); reactive~dwa 0.01/0.02/0.01/0.10 → 0.93/0.98/0.71/0.73; reactive~vo 0.01/0.03/0.01/0.10 → 0.96/0.98/0.65/0.73; mpc~dwa 1.00 (2s) → 0.73/0.40/0.89/0.93; mpc~vo 1.00 → 0.65/0.38/0.93/0.93; dwa~vo 0.27/0.31/0.33/0.34 → 0.22/0.45/0.55/0.44. Reading: closed-loop uncertainty does not drive the C3 result; the reactive–MPC pair is concordant under both holds; the hold-sensitive pairs are reactive vs DWA/VO; DWA–VO is unresolved everywhere. Descriptive; no claim changed.

## 2026-11-16 — mock review 3 (3/5 marginal accept) fixes applied
- P0 frozen-test pairing: RQ3 states both cells ran on seeds 1e6+60…119, same-seed paired, first 40 excluded (divergence states), no training/dev run touches the block.
- P0 49→7 mapping: Experiment A text states the seven candidates are the first-phase actions of the 49-sequence bank; a planner's choice is the first-phase action of its selected sequence; second phase replaced by hold + continuation (controller.act returns _seqs[best,0]).
- P0 Figure 6: caption and text say (a) is the 2D testbed (three development seeds, identical losses, 0.30–0.68) vs the 0.00 of every Isaac transfer round; (b) is Isaac bit-deterministic replay.
- P0 R_d ≈ MPC: four places now "no difference … detected under this/the evaluated protocol" (Exp A text, decomposition paragraph, protocol paragraph, Fig 7 caption); "neither superiority nor equivalence" retained.
- P1 closed-loop order uncertainty: joint bootstrap (scripts/exp_b_joint_boot.py, registered above) reported in RQ3 (one sentence) and supplement S5 (paragraph). Reactive–MPC concordant 0.91–1.00 under both holds; hold-sensitive pairs are reactive vs DWA/VO; DWA–VO unresolved everywhere.
- P1 Conclusion recency: "an association under the tested conditions".
- Related work: added wang2026drpe (arXiv 2609.32322; Wang, Fan, Huang), nakamura2024regret (CoRL 2024), merlis2024lookahead (NeurIPS 2024) with "That line asks which prediction errors matter for decisions; we ask how the execution protocol used to evaluate those decisions changes their agreement with realized closed-loop performance."
- Page budget: ~30 lines trimmed (intro, related, framework, RQ3, Limits, Conclusion, Table 5 rows/caption, Fig 7 width 0.42, Table 5 placement [!tb]). Official-kit build: main 10 pages, body ends p8 (Table 5 + Conclusion on p8), References pp. 9–10; supp 12 pages with the S5 joint paragraph; 0 errors/undefined; fonts embedded; no identity strings. submission/{main,supp}.pdf refreshed.

## 2026-11-17 — advisor round (Table 5 / Fig 2 / Conclusion / interface wording / Fig 1)
- P0 Table 5 RQ3 counterfactual row: "Action-level regret corroborates the closed-loop decision-quality gap but does not reliably rank all planners; short delays show no systematic loss in oracle action value."
- P0 Fig 2 regenerated from paper_icaps/fig/fig2_framework.py (copied from the CVPR script; CVPR figure untouched): Stage 3 box now "measured inference latency + imposed 15 ms/step allocation → evaluated replan rate"; labels switched to ICAPS terms (reference planner / lookahead planner / realized value of lookahead Δ / learned predictor). Fig 5 caption: latency under the imposed 15 ms-per-step allocation sets the evaluated replan interval.
- P0 Conclusion: "Lookahead gains depended on physical commitment, execution timing and the reference planner; under the tested sensing conditions, recent hazard observations were associated with better outcomes; the budget bought data, not inference; and a learned predictor collected it only through the planner's own geometry."
- P1 intro/RQ3/C2 wording: "joint prediction–evaluation interface" replaces "predictive representation" (intro para, RQ3 bullet, C2 title, supplement S4 title).
- P1 Fig 1: full \textwidth, figure 7.0×2.3 in (conditions strip removed, footer one short line, OP4 contrast enlarged with bold hold labels); caption shortened.
- Page budget: Conclusion first sentence and RQ3 closing numbers trimmed. Official-kit build: main 10 pages, body ends p8, References pp. 9–10; supp 12 pages; 0 errors/undefined; fonts embedded; no identity strings; submission/{main,supp}.pdf refreshed.

## 2026-11-17 (late) — abstract compressed, Figure 1 rebuilt around C3
- Abstract replaced by the advisor's ~150-word version (only change: "overturn an apparent benefit of model ensembling" → "do not reproduce an apparent benefit", matching the matched-data result). No numbers in the abstract.
- Figure 1 now fig/fig1_protocol.py (fig1_levels.py retired, kept in fig/): one decision state with the same candidate actions (left), two evaluation timelines (2-s hold vs deployment-matched 0.5-s hold) ending in the OP4 outcome (freezing planner ranked last in 0–9% vs 65–96% of resamples), one bottom line for the OP3b 15–18% limit; black/grey/one blue, 7.0×1.85 in, full text width. Caption = advisor's text + \cref{sec:rq3}; C3 in the intro now cites \cref{fig:story}. The scalar-risk vs residual-state regret contrast lives only in Fig 7 (unchanged, width restored to 0.52).
- Limits: HIL latency clause restored. Build (official kit): main 9 pages, body ends p8 with References starting on p8 and ending p9; supp 12 pages; 0 errors/undefined; one "Overfull \vbox (42.8pt) while \output is active" on page 1 (title/footnote column balancing; page 1 → 2 text continuity verified, nothing clipped); fonts embedded; no identity strings; submission/{main,supp}.pdf refreshed.

## 2026-11-17 — Figure 1 redrawn as a data figure (fig/fig1_rank.py)
- Rationale: the timeline version duplicated Fig 2's mechanism; Fig 1 now shows the finding only. Panel A: bump chart of the four analytic planners' rank under closed-loop success / 2-s-hold regret / deployed 0.5-s-hold regret (MPC continuation, collision outcome, 168 states; ranks by point estimate; annotation = fraction of episode-cluster resamples ranking the freezing planner last). Panel B: fraction of states whose candidate actions differ in collision outcome vs the pre-registered 20% criterion.
- Numbers computed from result files (not hand-entered): 2-s regret MPC 0.595, reactive 0.696, VO 0.762, DWA 0.768 (reactive second); 0.5-s regret MPC 0.185, VO 0.196, DWA 0.202, reactive 0.250 (reactive last); P(reactive last) 0.006 vs 0.905 (seed 0, 20k); spread fraction OP3b 2-s 0.80 (200), OP3b native 0.155 (200), OP4 2-s 0.976 (168), OP4 native 0.702 (168).
- fig1_protocol.py and fig1_levels.py retired (kept in fig/). Build: main 9 pages, refs from p8; page-1 vbox warning unchanged (nothing clipped). submission/main.pdf refreshed.

## Experiment C1 — Residual contribution audit (Rd vs R0) — PRE-REGISTRATION DRAFT 2026-11-17 (advisor plan; NOT ACTIVE: the experiment line is frozen until the user reopens it; no seeds consumed, nothing run)
Question: does the learned residual output add closed-loop value beyond constant-velocity extrapolation inside the same prediction–evaluation pipeline? Existing controls cannot say: Rf changes the input distribution, Rf2 removes residual and motion together.
Intervention (one variable): predicted hazard position = CV + α·residual. R0 = α 0; Rd = α 1. Identical inputs (velocities intact), CV extrapolation, static clearance, 0.38/0.70 m gate, selector, action bank, checkpoints, replan interval and model inference (the residual network runs and its output is discarded). Code: isaac/diag_week4.py, ResidualGeometryController.alpha, cell "R0" (added 2026-11-17).
Step 0 — regression check before any run: on logged states (results/w3_states.npz, CPU), α=1 must reproduce the unmodified controller's actions exactly on every state; α=0 must differ from Rf2 (velocities intact) and change clearance only through the residual term. Logged as pass/fail here before the pilot.
Heads: the three Week-5 residual heads (ckpt/iwm_op3b_w5_s1, _s2, _s3; shared frozen latent ensemble). Weights reused, no retraining, no selection.
Pilot (independent, not confirmatory): head s1 only, Rd and R0, 60 same-seed paired episodes on scratch block 6e6+0…59 (never used); estimates the paired success difference, its episode-level SD, the discordant-episode rate and the per-decision action-flip rate; sets the confirmatory sample size (target: 95% paired CI half-width ≤ 0.08 at the observed SD; provisional 200 paired episodes per head) and the minimum effect of interest (provisional 0.05 absolute success; fixed after the pilot, before the confirmatory block).
Confirmatory block: fresh block 7e6+0…(n−1), never used for development, diagnosis or Experiments A/B; identical seeds for Rd and R0 and across the three heads. Primary statistic per head: Δ_residual = success(Rd) − success(R0), 20k same-seed paired bootstrap, two-sided 95% CI. Readings fixed in advance: CI entirely > 0 → residual output has positive closed-loop increment for that head; CI spans 0 → no detected increment (not evidence of zero); equivalence is claimed only under a TOST with margin ±0.05 declared here. Program-level reading: ≥2 of 3 heads with CI > 0 → "residual increment replicated"; otherwise C2 is reworded to credit the prediction–evaluation interface, not residual learning. Heads are reported separately; the three blocks share seeds and are never pooled into 600 independent episodes.
Secondary: collision / timeout decomposition; per-decision action-flip rate Rd vs R0 on a common state distribution (CPU: the 17,757 Week-3 behaviour states in results/w3_states.npz, pre-specified; disagreement states are diagnostic only); beneficial/harmful flips and regret difference on the Experiment A OP3b states (requires Isaac replay with R0 added to the planner set); inference time per decision for both cells (must match).
Stopping rule: pilot and confirmatory block are each run once; nothing re-run or added after results. Failed readings are retained.
Experiment C2 (non-constant-velocity dynamics; D0/D1/D2 regimes with zero-shot and in-distribution protocols, plus an analytic constant-turn-rate baseline) is noted as the follow-on and is not registered here.
C1 Step 0 result (2026-11-17, CPU, scripts/c1_regression_check.py, results/c1_regression_check_s{1,2,3}.json; 1,000 Week-3 behaviour states sampled with seed 0, stateless act() per state): α=1 reproduces the reference controller's action on 1000/1000 states for all three heads; α=0 chooses a CV-feasible primitive on 115/115 hazard-present states checked against an independent pure-CV clearance (0 mismatches); R0 differs from Rf2 on 13.5% of states (identical across heads, as both are residual-free and deterministic); inference time 15.3–15.5 ms per decision for both α (network runs in R0, output discarded). Descriptive pilot input: the residual changes the chosen primitive on 7.9% / 8.4% / 7.8% of decisions (heads s1/s2/s3) on this state distribution. Step 0 = PASS; the pilot and confirmatory block remain unrun and unregistered-as-active pending the user's decision to reopen the experiment line and launch a GPU instance (both recent A10s unreachable 2026-11-17).

## Experiment C1 — ACTIVATED 2026-11-17 (user reopened the experiment line and launched a new Lambda instance <cloud-instance-ip>)
Deviation logged before any run: the new instance is an NVIDIA A100-SXM4-40GB, not an A10 (disk image carries ~/ICLR/drwm with ckpt/iwm_op3b_{bc,w4,w5_s1,s2,s3} and data/; md5 of iwm_op3b_w5_s1/iwm_state_s0.pt checked against local). Isaac-venv rebuilt by drwm/isaac/setup_instance.sh (log ~/ICLR/isaac_setup_c1.log). Code synced from local (alpha switch, cell R0).
Seed blocks fixed now: pilot = 6e6+0 … 6e6+59 (head s1; cells Rd, R0; 60 same-seed paired episodes; OP3b; replan interval and everything else as in Week-5). Confirmatory = 7e6+0 … 7e6+(n−1), n fixed after the pilot (provisional 200), identical seeds for Rd/R0 and across heads s1, s2, s3. Order: pilot → fix n and the minimum effect of interest (provisional 0.05) in this ledger → confirmatory, each cell run once. Protocol otherwise as in the draft above. The pilot is NOT confirmatory and its episodes are never reused.
C1 pause 2026-11-18 02:2x UTC: user chose to switch from the A100 (<cloud-instance-ip>) to an A10. Last known state of the A100 chain: setup done 02:15:50 UTC, 2-episode R0 smoke on scratch block 5e6 started 02:15:56; the pilot (block 6e6) had not been observed to start; the instance then became unreachable (assumed terminated), so the chain's final state is unknown and nothing from it is used. To keep the pilot block provably untouched, the pilot moves to block 8e6+0 … 8e6+59 on the A10; the confirmatory block stays 7e6 (never started). Everything else as registered.
C1 resumed 2026-11-18 on A10 <cloud-instance-ip> (same disk image: ckpt md5 of iwm_op3b_w5_s1/iwm_state_s0.pt = 5922c0e04709 matches local; code re-synced; isaac-venv rebuilt by setup_instance.sh). Chain: smoke R0 2 episodes on 5e6 → pilot head s1, cells Rd/R0, block 8e6+0…59. Hardware now matches the paper (A10); the A100 deviation note above applies to nothing that is used.
C1 PILOT RESULT (2026-11-18 05:31 UTC, A10, head s1, block 8e6+0…59, isaac/results/c1_pilot_s1.json; NOT confirmatory, never reused): success Rd 0.350 vs R0 0.483, Δ_residual −0.133 [−0.300, +0.033] (20k paired bootstrap), wins 9 / losses 17 / ties 34; collision 0.37 vs 0.30, timeout 0.28 vs 0.22; paired-difference SD 0.650, 26/60 discordant; gated fraction 0.41 vs 0.31, fallback 0.23 vs 0.11, hard-gate disagreement with the analytic clearance 0.175 (Rd) vs 0.000 (R0, as it must be). Recorded as is; the point estimate favours R0 and is not used for anything except the sample-size and margin decisions below.
C1 CONFIRMATORY DESIGN FIXED (before launch): n = 250 same-seed paired episodes per head on block 7e6+0 … 7e6+249 (pilot SD 0.65 → 95% CI half-width ≈ 0.08); minimum effect of interest = 0.10 absolute success (advisor's 5–10-point range; chosen so that the design can both detect it and, via TOST with equivalence margin ±0.10, support equivalence if the estimate is near zero); readings as registered: CI entirely > 0 → positive residual increment; CI entirely < 0 → the residual output is harmful on this block (reported as such); CI spans 0 and TOST at ±0.10 passes → practically equivalent; CI spans 0 and TOST fails → no detected increment, not evidence of zero. Program-level reading unchanged (≥2 of 3 heads). Two chains on the one A10 (never more than two Isaac instances): chain A = heads s1 then s2, chain B = head s3; outputs isaac/results/c1_conf_s{1,2,3}.json. Each cell run once.
C1 CONFIRMATORY RESULT (runs finished 2026-11-18 14:47 UTC (s1, s3) and 23:10 UTC (s2); analysed 2026-11-19; A10 <cloud-instance-ip>; block 7e6+0…249, 250 same-seed paired episodes per head; isaac/results/c1_conf_s{1,2,3}.json; scripts/c1_analyze.py, 20k paired bootstrap, seed 0):
| head | Rd | R0 | Δ_residual 95% CI | wins/losses/ties | 90% CI (TOST ±0.10) | pre-registered reading |
| s1 | 0.468 | 0.472 | −0.004 [−0.080, +0.072] | 46/47/157 | [−0.068, +0.060] PASS | spans 0, equivalent at ±0.10 |
| s2 | 0.496 | 0.472 | +0.024 [−0.048, +0.096] | 43/37/170 | [−0.036, +0.084] PASS | spans 0, equivalent at ±0.10 |
| s3 | 0.512 | 0.472 | +0.040 [−0.040, +0.120] | 57/47/146 | [−0.028, +0.108] fail | spans 0, no detected increment |
R0 is bit-identical across the three heads (success 0.472, collision 0.22, timeout 0.31, gated 0.314, fallback 0.107, gate disagreement with the analytic clearance 0.000), as it must be (residual-free, deterministic given seeds). Rd: collision 0.23–0.24 (+0.016 to +0.028 vs R0), timeout 0.26–0.29 (−0.024 to −0.056), gated fraction 0.31–0.34, hard-gate disagreement with the analytic clearance 0.181 / 0.193 / 0.187 — the residual changes the feasibility verdict on ~19% of decisions and trades a few timeouts for a few collisions, with no net success change. Pilot (block 8e6, −0.133) not pooled, not reused.
PROGRAM-LEVEL READING (fixed in advance): 0 of 3 heads with CI > 0 → the learned residual output has no detected closed-loop increment over constant-velocity extrapolation inside the same pipeline; two of three heads are equivalent at ±0.10 and the third misses equivalence by 0.008. Consequence for the paper, as pre-registered: C2 credits the prediction–evaluation interface (CV extrapolation + analytic clearance through the repaired selector), not residual learning; the Rd − Rf / Rd − Rf2 contrasts are re-read as the value of motion information through that interface, with the learned residual's own share ≈ 0. Secondary (registered) mechanism audit on the Experiment A OP3b states (R0 choice at the 200 states, scored with the existing true branches) to follow; CPU flip rate on Week-3 states already logged (7.8–8.4%). Instance idle after the audit → user to terminate via the console.
C1 MECHANISM AUDIT RESULT (2026-11-19, A10; isaac/c1_audit_r0.py → isaac/results/c1_audit_r0_op3b.json; scored by scripts/c1_audit_score.py against the stored Experiment A true branches; Week-4b checkpoint = Exp A's rd): replay regression 200/200 states reproduce the recorded rd choice with bit-identical state vectors. R0 differs from Rd on 11/200 pre-specified decision states (5.5%). Under both continuations (MPC and hold-aware reactive), of the 11 flips 2 are beneficial to Rd, 1 harmful, 8 neutral on the collision outcome; regret(Rd) − regret(R0) = −0.005 [−0.020, +0.010] (episode-cluster bootstrap). Reading: the residual rarely changes the chosen action on the common state distribution and the changes do not alter the counterfactual outcome; consistent with the null closed-loop increment. Descriptive, registered as secondary. All C1 runs complete; A10 <cloud-instance-ip> idle → user to terminate via the console.
Paper updated for C1 (2026-11-19): abstract, intro C2, RQ3 "Residual-only control" paragraph (confirmatory values, equivalence readings, gate-disagreement 18–19%, audit flips 11/200), Table 5 RQ3-representation row, Limits, Conclusion, §3 confirmatory list; supplement S4 subsection "Residual-only control (Experiment C1)" with the three-head table and the audit. Official-kit build: main 10 pages, body ends p8, References pp. 9–10; supp 12 pages; 0 errors/undefined; fonts embedded; no identity strings or IPs; submission/{main,supp}.pdf refreshed.

## 2026-11-19 — advisor wording round after C1 (no experiments)
- RQ3 title → "From Prediction to Action — Diagnosing the Prediction–Evaluation Interface"; Residual-only paragraph now carries the audit regret difference −0.005 [−0.020, +0.010] in the main text; Conclusion sentence → "planning value was recovered through structured hazard-state prediction with analytic geometric evaluation, with no detectable additional benefit from the learned residual under the tested near-constant-velocity dynamics." Offsetting trims in Limits and the RQ3 closing sentence. Build: main 10 pages, body ends p8; submission/main.pdf refreshed.

## P1 — Three-way interface comparison on a fresh block — PRE-REGISTRATION DRAFT (NOT ACTIVE; requires the user's go and a GPU instance)
Question: on a block none of R0 / scalar-risk / analytic has seen, is the recovered capability carried by the interface (CV extrapolation + analytic clearance through the repaired selector) rather than by learning? Cells, same seeds, OP3b: R0 (α=0, Week-5 head s1 checkpoint, residual output discarded); RH = learned scalar-risk head through the same repaired selector (ckpt/iwm_op3b_bc, the "learned risk head, same selector" configuration of Table 3); S1d = analytic planner. Block 9e6+0…249 (never used), 250 same-seed paired episodes per cell, each cell once. Primary statistics: success(R0) − success(RH), expected > 0 (confirmatory, 95% paired CI lower bound > 0); success(R0) − success(S1d) with TOST ±0.10 (equivalence of the interface with the analytic planner; a difference in either direction is reported as such). Secondary: collision/timeout, gated fraction, fallback, decision time. Sample size: 250 gives half-width ≈ 0.08 at the C1 SD; the TOST at ±0.10 can pass only if |Δ̂| ≲ 0.02. No reading of C1 is revised by P1. Scripts: diag_week4.py cells R0 and S1d exist; RH needs a cell mapping to RepairedWMController(bc, selector="S2") (diag_week2) — to be added before launch.
P2 (offline clearance-threshold sensitivity 0.30–0.46 m on the Experiment A states) needs the states' grids, which Exp A did not store → requires an Isaac replay (as the C1 audit did) to recompute clearances per threshold; registered as offline sensitivity only, no threshold re-selection. P3 (Jetson timing of CV+geometry vs Rd+geometry) is a deployment measurement on the edge-wm bench; neither started.
P1 ACTIVATED 2026-11-19 (user's go). Cells on block 9e6+0…249 (never used), OP3b, 250 same-seed paired episodes each, each cell once, A10 <cloud-instance-ip>: R0 (ResidualGeometryController α=0, ckpt/iwm_op3b_w5_s1; residual network runs, output discarded), RH (RepairedWMController, selector "S1", ckpt/iwm_op3b_bc = the Table-3 "learned risk head, same selector" / Ap1d configuration), S1d (analytic planner, dynamic). Primary: success(R0) − success(RH), confirmatory, pass = 95% paired CI lower bound > 0; success(R0) − success(S1d) read by TOST ±0.10 (equivalent / not equivalent / different in a stated direction). Secondary: collision, timeout, gated fraction, fallback, decision time. Order fixed: R0, RH, S1d in one chain; output isaac/results/c1_p1.json; nothing re-run or added after results. C1 readings are not revised by P1.
P1 PROTOCOL ERROR found 2026-11-19 19:10 UTC, before any paper text: the "RH" cell was never the scalar-risk head. diag_week4.py dispatches cells by prefix (`cell.startswith("R")` → ResidualGeometryController) before the new `cell == "RH"` branch, so "RH" ran as Rd (head s1, α=1) on block 9e6. Evidence: its gated fraction 0.334, fallback 0.125 and gate-disagreement 0.188 match Rd (0.31–0.34 / 0.10–0.13 / 0.18–0.19), not the Week-3 Ap1d control (gated 0.09, fallback 0.001, success 0.000). The cell is renamed "Rd_s1_misdispatched" in isaac/results/c1_p1.json and reported only as an accidental, unregistered Rd(s1) replicate on 9e6: Rd 0.532 vs R0 0.480, Rd − R0 = +0.052 [−0.028, +0.132] (59/46/145), consistent with C1 and not used for any confirmatory reading. The true RH cell (RepairedWMController, selector S1, ckpt/iwm_op3b_bc) is run now on the same block 9e6+0…249 with the dispatch fixed; R0 and S1d results stand (already run once). The R0 − S1d reading (−0.016 [−0.064, +0.032], TOST ±0.10 PASS, 18/22/210) is unaffected.
P1 RESULT (RH re-run finished 2026-11-19 21:26 UTC; isaac/results/c1_p1.json; block 9e6+0…249, 250 same-seed paired episodes per cell, OP3b, A10): R0 0.480 (coll 0.18, tout 0.34, gated 0.325, fallback 0.12); RH (scalar-risk head, S1 selector, ckpt/iwm_op3b_bc) 0.000 (coll 0.59, tout 0.41, gated 0.091, fallback 0.000 — matches the Week-3 Ap1d control: gated 0.09, 0.000); S1d 0.496 (coll 0.21, tout 0.29, gated 0.327). Primary: R0 − RH = +0.480 [+0.420, +0.540], 120 wins / 0 losses / 130 ties → PASS (lower bound > 0). R0 − S1d = −0.016 [−0.064, +0.032], 18/22/210, 90% [−0.056, +0.024] → TOST ±0.10 PASS (equivalent). S1d − RH = +0.496 [+0.436, +0.560]. Reading (fixed in advance): the recovered capability is carried by the interface (CV extrapolation + analytic clearance through the repaired selector), which is equivalent to the analytic planner and 48 points above the scalar-risk head through the same selector; learning contributes nothing detectable on this task. The misdispatched Rd(s1) cell (0.532) stays labelled as an accidental replicate. All P1 runs complete; A10 <cloud-instance-ip> idle → user to terminate via the console.
Paper updated for P1 (2026-11-19): RQ3 residual-only paragraph now ends with the three-way result (R0 0.48 vs scalar-risk 0.00, +0.48 [+0.42, +0.54], 120 wins to 0; R0 vs analytic −0.02 [−0.06, +0.03], TOST ±0.10); the 60-episode dev-block sentence (risk head 0.00, Rd +0.43, 26 wins to 0) removed from the main text as superseded (remains in Table 3 and the supplement); Limits HIL clause dropped for space; supplement S4 C1 subsection extended with P1 and the mis-dispatch disclosure. Build: main 10 pages, body ends p8, References pp. 9–10; supp 13 pages; 0 errors; fonts embedded; no identity strings; submission/{main,supp}.pdf refreshed.

### Advisor round after P1 (2026-11-19): five wording/figure fixes + organizing sentence
Applied, no new experiments. (1) Limits now states which comparison is which: the residual-head-vs-analytic comparison found no difference without establishing equivalence; the residual-free (R0 vs S1d) equivalence covers task success only, not collision/timeout rates or the chosen actions; representation/evaluator/selector not factorized. (2) "real physics" replaced everywhere (intro x2, RQ1 validation paragraph title, RQ3 regret protocol, supp) by "PhysX-based simulation" / "simulated ground-truth dynamics". (3) C2 contribution reworded: "a structured prediction–evaluation pipeline … recovers closed-loop performance where direct scalar-risk prediction through the same selector does not (+0.48 on fresh seeds) … the pipeline is credited as a whole, not any single component"; RQ3 bullet shortened. (4) Table 5 RQ3 representation row now carries P1: residual-free pipeline +0.48 over scalar-risk head, equivalent (±0.10) to the analytic planner, residual no detectable share. (5) Figures: Fig 1 fonts +0.5 pt (canvas 7.0×1.85); Fig 4 ticks/labels/legend enlarged (legend moved above the data, ncol=2, ylim −0.25…0.56; canvas 3.35×1.85), script copied to paper_icaps/fig; Fig 7 (fig_regret) rebuilt at near-1:1 scale (canvas 2.35×1.28 at 0.7\columnwidth), short rotated labels, legend dropped (caption keeps "hollow markers = reactive continuation"). (6) Intro organizing sentence (advisor's): "Predictive planning must then be evaluated at three distinct levels: whether foresight creates a decision opportunity, whether a prediction–evaluation pipeline exploits that opportunity, and whether the counterfactual protocol used to score it faithfully measures its realized value. One question per level organizes the paper." Conclusion: "a structured prediction–evaluation pipeline recovered planning value". Page budget restored by trims (Fig 1 caption, intro gap sentence, C3 closing clause, RQ3 Rf/Rf2 and Rd–S1d sentences, audit "trading timeouts" clause); Table 5 columns 1.62/5.78 cm; tab:budget tabcolsep 3.5 pt (clears pre-existing 4.5 pt overfull). Build: main 10 pages, body ends p8 (Conclusion last on p8), References pp. 9–10; supp 13 pages; 0 errors; fonts embedded; no identity strings; submission/{main,supp}.pdf refreshed.

### C3 action-bank subset audit — registered 2026-11-20 BEFORE running (exploratory, offline, no new runs)
Motivation: advisor/mock-review question whether the C3 protocol result depends on the particular 7 first-phase primitives. Data: existing exp_a_op3b/op4.json and exp_b_op3b/op4_native.json; MPC continuation, collision outcome (headline arm). For every subset of the 7 primitives of size 6 (7 subsets), 5 (21) and 4 (35): (i) discriminability = fraction of states whose subset candidates differ in outcome, at OP3b and OP4 under the 2-s and native holds; (ii) OP4 ranking: regret recomputed with the best action restricted to the subset, on states where all four analytic planners' chosen action lies in the subset (a planner cannot be re-choosed offline); P(freezing reactive last) by episode-cluster bootstrap (5,000). Pre-stated readings: R1 (hold reversal bank-robust) if P(reactive last) < 0.10 at 2 s and > 0.50 at native for every size-6 subset with ≥ 100 retained states; R2 (OP3b native non-discriminability bank-robust) if the native spread fraction stays < 0.20 for every size-6 and size-5 subset; R3 (OP4 native remains discriminable) if its spread fraction stays > 0.20 for every subset. Stated limitation: subsets are a conditional check on bank composition; a denser bank needs new Isaac branches (separate registration). Outputs: isaac/results/c3_bank_subset_audit.{json,txt}. No paper text changes before the result is in.
Result (2026-11-20, scripts/c3_bank_subset_audit.py → isaac/results/c3_bank_subset_audit.{json,txt}): R2 PASS — OP3b native spread fraction 0.125–0.155 for all size-6 subsets, 0.095–0.150 for all size-5 (0.070–0.145 size-4), always below 0.20; R3 PASS — OP4 native spread 0.61–0.70 (size-6), 0.46–0.68 (size-5), 0.38–0.65 (size-4), always above 0.20. R1 FAIL as registered: 6 of 7 leave-one-out subsets reproduce the reversal (P(reactive last) 2-s hold 0.000–0.023 and native 0.80–0.96 for dropping 1, 2, 4, 5, 6; dropping 3 gives 0.112 at 2 s, over the 0.10 line by 0.012, and 0.867 at native); dropping primitive 0 (the modal choice of all four planners: 68/87/86/47 of 168 OP4 choices) retains 68 states, below the registered 100, and does not reproduce the reversal there (0.584 / 0.141). Reading: discriminability verdicts (R2, R3) are robust to bank composition; the ranking check is confounded by selection (removing a primitive removes the states where planners chose it, so retained states are a non-random subset) and is reported as 6/7 with the stated miss, not as a pass. A re-choice test needs planners re-run on the restricted bank and a denser bank needs new Isaac branches — not done. Size-5/4 ranking rows retained in the JSON, not interpreted (n down to 16).
Paper updated for the bank-subset audit (2026-11-20): RQ3 OP3b sentence adds "(7–16% for every subset of 4–6 primitives)"; Table 4 caption states the four arms are the continuation/outcome robustness check (mock-review question, no new experiment); Related Work sharpened against planning-aligned regret / AD-WM ("scores a predictor under one fixed branching protocol; we hold the predictors fixed and vary the protocol"); Limits: "bank composition was tested only by subsets (supplement), not by a denser bank"; supplement Experiment B gains the paragraph "Action-bank subset audit" with R1 fail / R2 pass / R3 pass as registered, primitive names (0 forward, 3 slow) and the selection confound. Trims to hold the page: Table 4 caption last sentence, "pull in opposite directions", "(0.86 in closed loop)", "in all eight arms", Limits factorization clause (now in C2 "crediting the pipeline as a whole"), intro three-levels wording; Fig 1 canvas 7.0×1.8, Fig 4 3.35×1.8, Fig 7 2.35×1.2. Build: main 10 pages, body ends p8; supp 13 pages; 0 errors; fonts embedded; no identity strings; submission/{main,supp}.pdf refreshed.
Correction of reporting (2026-11-20, advisor): under the registered R1 criterion the leave-one-out tally is 5 of 6 eligible subsets PASS (drop forward_left, forward_right, stop, rotate_left, rotate_right), 1 of 6 FAIL (drop slow: 0.112 at 2 s vs < 0.10), and 1 subset INELIGIBLE (drop forward: 68 retained states < 100). "6/7 reproduce the reversal" is the phenomenon count, not the criterion count; the supplement paragraph is to say both. R1 formal verdict: FAIL.

## Experiment C3-B — Action-bank robustness of the protocol result (11 primitives) — REGISTERED 2026-11-20 BEFORE ANY RUN (advisor-approved; last new experiment of the paper)
**Question.** Does the C3 protocol result (OP4: the 2-s hold mis-ranks the freezing planner, the deployed 0.5-s hold does not; OP3b: the native 0.1-s hold leaves < 20% of states discriminable) survive a second, denser discretization of the candidate action set? This is an action-space robustness test, NOT a matched-compute experiment: the MPC's two-phase bank grows from 49 to 121 sequences (search budget ≈ 2.5×), stated up front.
**Bank.** The seven original primitives (0 forward 1.0/0; 1 forward_left 0.8/+0.9; 2 forward_right 0.8/−0.9; 3 slow 0.3/0; 4 stop; 5 rotate_left 0/+1.2; 6 rotate_right 0/−1.2; v as a multiple of the OP speed cap, ω rad/s) plus four new ones at indices 8–11: 8 forward_left_gentle 0.9/+0.45; 9 forward_right_gentle 0.9/−0.45; 10 medium 0.6/0; 11 creep 0.15/0. Action costs (same scale as the original table): 0.01, 0.01, 0.02, 0.07. Index 7 (reobserve) stays unused as in all Isaac OPs. The extension is installed at runtime (isaac/bank11.py) into the 2D action table used by the geometric scorer and into the Isaac bridge table; no global file changes, so every earlier script reproduces unchanged.
**Planners.** MPC: horizon 25, same scorer, feasibility rule, incumbency and costs, bank = all 121 two-phase sequences over the 11 primitives. VO and DWA: same classes, candidate set = 11 single-primitive sequences. Hold-aware reactive (VFH): UNCHANGED — its candidates are scan headings, not bank entries; it is the freezing planner whose rank is at issue, and changing it would change the phenomenon under test. The residual-state and risk-head planners are not part of this experiment.
**Closed-loop baseline (new reference order).** OP4, the four planners above with the 11-bank, 100 episodes each, seeds 10^6+0…99 (the same evaluation seeds as the original audit cells results/isaac_q1_op4_A_{hold,dwa,vo}.json; evaluation only), replan interval 5 steps, same calibration and env settings as run_validation.py. Output results/c3_bank11_cl_op4.json. The new success order is the reference for R1; the original 7-bank order is not reused.
**Counterfactual branches.** The SAME decision states as Experiments A and B (OP3b: 200 chosen states; OP4: 168), replayed from the recorded behaviour prefixes; nothing is re-sampled and no state is dropped (states whose prefix ends early are recorded as skipped, as in Experiment A). At each state: planner choices recomputed with the 11-bank planners; every one of the 11 primitives branched under two continuations (μ1 = the 11-bank MPC, μ2 = hold-aware reactive) and two holds (20 steps + 100-step continuation, as Experiment A; native hold = the OP replan interval, 1 step at OP3b and 5 at OP4, inside the fixed 120-step window, as Experiment B). Outcomes per branch as before (collided, success, steps, min margin, progress). Primary arm: μ1, collision outcome; all four arms reported. Scripts: isaac/exp_c3_bank11_branch.py (resumable JSON per OP: results/c3_bank11_op3b.json, results/c3_bank11_op4.json), isaac/exp_c3_bank11_cl.py, scripts/c3_bank11_analyze.py.
**Analysis (fixed).** Regret per state and planner = max over the 11 candidates of the outcome minus the outcome of the planner's chosen primitive (states with any valid outcome; the spread fraction counts states whose candidates differ). Episode-cluster bootstrap (20,000 resamples over the behaviour episodes) for P(hold-aware reactive ranked last) and for γ (Goodman–Kruskal, ties dropped) against the NEW closed-loop order; joint resampling of the closed-loop cells as in the supplement.
**Pre-stated criteria (the same three as the subset audit, read against the new bank).** R1 (OP4 hold reversal): applies only if the new closed-loop order places the hold-aware reactive planner last (success, point estimate); then PASS if P(reactive last) < 0.10 at the 2-s hold AND > 0.50 at the native 0.5-s hold (μ1, collision). If the reactive planner is not last in the new closed loop, R1 is reported as NOT APPLICABLE and the per-arm γ against the new order is reported instead, with no reversal claim. R2 (OP3b native non-discriminability): PASS if the native spread fraction (μ1, collision) < 0.20. R3 (OP4 native discriminability): PASS if > 0.20. Secondary, not criteria: γ per arm; the 2-s/native spread fractions at both OPs; MPC-vs-others paired regrets. A full pass means the result is reproduced under a second discretization, not that it holds for all action spaces; a failed R1 narrows C3 to a discretization-dependent evaluation phenomenon in the paper. Whatever the outcome, everything is reported.
**Pre-check (technical only, before the formal run; outputs discarded, not results).** On 3 states per OP: (a) the four new actions are realized in Isaac (commanded v, ω applied; branch outcomes recorded for indices 8–11); (b) regression: 7-bank planners constructed through the new code path reproduce the recorded Experiment A choices on those states; (c) wall time per branch and per closed-loop episode → budget. Budget estimate from Experiments A/B (7.7 s and ≈ 4 s per branch): branches 368 × 11 × 2 continuations × (1 + 1) holds = 16,192 (8,096 per hold) ≈ 26 h sequential, two OP processes in parallel ≈ 14 h wall, plus the closed-loop cells (400 episodes). Stop rule fixed now: if the pre-check projects > 40 h wall with two processes, the μ2 (reactive-continuation) arms are dropped from the native hold only, decided and recorded before the formal launch; nothing else is trimmed after launch.
**Compute.** A10 <cloud-instance-ip> (idle, already provisioned). Launch only after this entry and the pre-check are logged. After this experiment the experiment line is frozen for the ICAPS submission regardless of result.
**C3-B pre-check (2026-11-20 02:35–02:53 UTC, A10; outputs in isaac/results/precheck/, discarded as results).** (a) New actions realized: at every pre-check state all 11 candidates return outcomes, and the four new primitives give progress values distinct from their neighbours (e.g. OP4 state 0: forward 2.20 m, gentle-left 2.08, medium 2.22, creep 12.9 of a 16-m goal); the 11-bank MPC selected a new primitive (8 or 9) at 3 of 6 states, VO/DWA at 1. (b) Regression: 7-bank planners built through bank11.build_analytic reproduce the recorded Experiment A choices for MPC, VO and DWA at 6/6 states. The hold-aware reactive planner matched at 5/6: at OP4 state 1 (ep 3, t 16) Experiment A recorded rotate_right (6) while a fresh instance returns rotate_left (5; sin of goal bearing +0.43). Cause found: ReactiveController keeps a committed rotation direction (_rot_dir) that planner_choices never clears, and the same instance serves as the μ2 continuation, so in Experiments A and B the reactive choice at a decision state could inherit the direction committed at the end of an unrelated earlier branch rollout; likewise each μ2 continuation started with the direction left by the previous branch. Offline count: the recorded direction differs from the fresh rule at 14 of 168 OP4 states (of 55 where the reactive planner rotates) and 1 of 200 OP3b states. (c) Timing: OP4 70–155 s per state (≈ 2.7 s/branch) → ≈ 5.5 h for 168 states; OP3b 224–235 s per state (≈ 5.2 s/branch) → ≈ 13 h for 200 states; closed-loop ≈ 4 s/episode → < 1 h for 400. Projected ≈ 13 h wall with the two OP processes in parallel, below the 40-h stop rule: ALL four arms retained.
**Amendments registered BEFORE the formal launch (nothing formal run yet):** A1 — the reactive planner's decision-state choice is computed with the rotation commitment cleared (FreshReactive.reset() in bank11.py), so a choice is a function of the state alone; the carry-over choice is also recorded (reactive_choice_carry) for audit only. A2 — every μ2 branch continuation starts with the commitment cleared (reset before each branch), and every closed-loop episode likewise (run() calls reset()). Within an episode or a continuation the commitment behaves exactly as before. A3 — OFFLINE AUDIT of Experiments A/B, registered now before computing: at the 14 + 1 affected states substitute the fresh direction (5 if sin(goal bearing) > 0 else 6; both rotation outcomes exist in the recorded bank) and recompute, for all eight OP4 arms, γ against the closed-loop order and P(reactive last) with the same 20k episode-cluster bootstrap, plus the reactive − MPC paired regret; report original and corrected side by side (scripts/exp_ab_fresh_reactive_audit.py → isaac/results/exp_ab_fresh_reactive_audit.txt). The μ2-continuation carry-over cannot be corrected offline and is stated as a limitation of Experiments A/B; C3-B carries the fix. The paper's C3 numbers are updated only if the corrected values differ; either way the audit is reported in the supplement.
**C3-B FORMAL LAUNCH 2026-11-20 (after the above):** ~/ICLR/c3b_formal_op4.sh (OP4 branches → OP4 closed-loop cells) and ~/ICLR/c3b_formal_op3b.sh (OP3b branches), two Isaac processes, PID files ~/ICLR/c3b_formal_op{4,3b}.pid, logs ~/ICLR/logs/c3b_*.log. Outputs isaac/results/c3_bank11_op4.json, c3_bank11_op3b.json, c3_bank11_cl_op4.json.
**A3 RESULT (2026-11-20, scripts/exp_ab_fresh_reactive_audit.py → isaac/results/exp_ab_fresh_reactive_audit.txt; progress outcome = −1 if collided else progress, the paper's definition; "orig" reproduces every Table 4 number exactly).** 14/168 OP4 and 1/200 OP3b states carried a rotation direction. Corrected (fresh) vs original, OP4, P(reactive last): 2-s hold 0.002/0.010/0.002/0.052 (was 0.006/0.019/0.004/0.089) and native hold 0.973/0.998/0.768/0.812 (was 0.905/0.957/0.650/0.710) for μ1-collision/μ1-progress/μ2-collision/μ2-progress; γ point estimates unchanged in all eight arms (0.00/0.00/+0.20/0.00; +0.67/0.00/+1.00/+0.67), two native intervals tighten ([0,1] instead of [−0.20,1] and [−0.33,1]); reactive − MPC at the native hold (μ1, collision) +0.077 [+0.023, +0.139] (was +0.065 [0.000, +0.139]). Reading: the artifact affected only the rotation direction at blocked states and its removal strengthens, not weakens, the protocol reversal; the C3 claim stands. Decision (per the registered rule "numbers updated if they differ"): the paper adopts the corrected choices everywhere the reactive planner's recorded decision enters (Table 4, Fig 1, Fig 7, joint bootstrap, subset audit, RQ3 text), with the original values retained in the supplement audit paragraph; raw result files are not modified — the correction is applied in memory by scripts/fresh_choices.py.
**Paper updated for A3 (2026-11-20).** Corrected reactive choices applied through scripts/fresh_choices.py in exp_a_analyze, exp_b_analyze, exp_b_tau_boot, exp_b_joint_boot, c3_bank_subset_audit, fig1_rank, fig_regret (each prints "fresh reactive choices applied: 14 / 1"). Main text: Table 4 second block now 0.00/0.01/0.00/0.05 (2 s) and 0.97/1.00/0.77/0.81 (native); γ intervals [−0.20, 0.33] (2 s/reactive/collision), [0.00, 1.00] (native/reactive, both outcomes); RQ3 text "last in 97% and 77%", "+0.077 [+0.023, +0.139]", "MPC first in 34–90%", "not last in 95–100%", joint concordance "95–100%", hold-sensitive pairs "0–6% → 77–100%"; Fig 1 caption/annotation "last in 0% vs. 97% of resamples". Supplement: OP4 eight-arm table reactive column (0.70→0.70 [0.63,0.76], 7.98→7.99, 0.70→0.68, 5.53→5.46, 0.25→0.26, 3.03→3.28, 0.32→0.33, 3.13→3.21), γ table (all rows), joint-resampling paragraph, OP3b table (1.67→1.65, 0.24→0.23, 2.15→2.13), subset-audit paragraph, plus the new paragraph "Reactive rotation-direction audit" with original-vs-corrected values and the μ2 limitation. Subset audit re-tally with corrected choices (c3_bank_subset_audit.json regenerated): R1 PASS on all 6 eligible leave-one-out subsets (2-s 0.001–0.039, native 0.85–0.99), drop-forward still ineligible (68 states; 0.70/0.38); R2, R3 unchanged PASS. Build: main 10 pages, body ends p8; supp 13 pages; 0 errors; submission PDFs refreshed. C3-B formal runs in progress on the A10 (PIDs 25318 OP4 chain, 25321 OP3b chain).

### 2026-11-20 18:30 UTC — C3-B status + execution-order integrity check (registered before running)
- OP4 chain finished: branches 168/168 (7392/7392 non-null), exit 0 at 11:09 UTC; closed-loop 400 episodes exit 0 at 11:40 UTC; 0 tracebacks. OP3b chain still running (136/200 at 18:10 UTC; 7–13 s/branch, slower than the 5.2 s pre-check; ETA ≈ 01:30 UTC 21 Nov).
- New 11-bank closed-loop OP4 (100 ep each, seeds 1e6+0..99): MPC 0.66 > DWA 0.43 > VO 0.37 > reactive 0.08 (collision 0.34/0.43/0.59/0.92). Reactive last → R1 applicable. Logged here before any branch analysis; R1/R2/R3 will be produced once, by scripts/c3_bank11_analyze.py, on the complete data.
- Audit-only carry field: at 83/168 OP4 states the reactive planner still held a stale rotation direction on arrival, and at 16/168 the stale choice differs from the fresh one — the A1/A2 resets were necessary.
- Advisor (18:xx UTC) asked for a minimal μ2 isolation check before analysis. Code check: ReactiveController's only mutable attribute is `_rot_dir` (src/drwm/baselines.py:33,76,78); it is cleared by reset() before every decision-state choice (planner_choices) and before every branch (exp_c3_bank11_branch.branch); the MPC continuation's only mutable attribute `_last_action` is cleared before every branch (exp_a_formal.branch:58) and before planner_choices. Every branch re-resets the env to the episode seed and replays the prefix (replay_branch.run_prefix).
- Empirical check (isaac/exp_c3_bank11_replay.py, written now): states chosen by numpy default_rng(2026) → OP4 indices [4, 29, 107, 140]; OP3b indices [50, 87] (from the 136 states already complete). All 44 branches per state re-executed in two orders different from the formal run (reversed; random.Random(2026) shuffle), with every continuation action logged. PASS criteria (fixed now): (a) every replayed branch outcome (collided, success, steps, min_margin, progress) equals the formal record exactly in both orders; (b) planner choices equal the formal choices; (c) continuation action sequences are identical between the two orders. Any mismatch is a protocol defect: fix the executor and rerun the affected arms (not an offline correction). Runs as the second Isaac process alongside the OP3b chain.
- Result (20:0x UTC): execution-order replay PASS. 6 states (OP4 [4, 29, 107, 140]; OP3b [50, 87]) × 44 branches × 2 orders = 528 replayed branches: outcome mismatches 0 (collided/success/steps/min_margin/progress all equal to the formal records), planner-choice mismatches 0, action-sequence mismatches between the two orders 0 (scripts/c3_bank11_replay_check.py → isaac/results/c3_bank11_replay_check.txt). Branch results are order-independent; the μ2/μ1 continuations carry no state between branches. Files: isaac/results/c3_bank11_replay_op{4,3b}.json. Replay process exited; the OP3b formal chain continues alone.

### 2026-11-21 01:55 UTC — C3-B RESULT (registered analysis, run once on complete data)
- OP3b chain exit 0 at 00:55 UTC (200/200 states, 8800/8800 branches, 0 tracebacks). Both chains complete; `scripts/c3_bank11_analyze.py` run once → `isaac/results/c3_bank11_analysis.{json,txt}`.
- **Verdicts: R1 FAIL, R2 PASS, R3 PASS.**
- Closed loop (11-bank, OP4): MPC 0.66 > DWA 0.43 > VO 0.37 > reactive 0.08 — same order as the 7-bank reference; R1 applicable.
- OP4 arms (168 states, 45 clusters, 20k): P(reactive last) / point γ [95%]:
  - 2 s: μ1-coll 0.77 / +0.67 [0, 1]; μ1-prog 0.86 / +0.67; μ2-coll 0.34 / 0.00 [−0.33, 1]; μ2-prog 0.84 / +0.67.
  - native (0.5 s): μ1-coll 0.02 / −0.33 [−1, +0.6]; μ1-prog 0.02 / −0.33; μ2-coll 0.52 / +0.33; μ2-prog 0.70 / +0.33.
  - R1 criterion (μ1-coll): 2 s P(last)=0.775 (needed <0.10), native 0.019 (needed >0.50) → FAIL in both halves; the 7-bank reversal (0.00 → 0.97) does not reproduce; under the 11-bank the 2-s hold agrees with the closed loop and the native hold does not.
  - Descriptive add-on (post-hoc, not a verdict): reactive − MPC regret, μ1-coll: 2 s +0.161 [+0.072, +0.249]; native −0.036 [−0.108, +0.041]; P(reactive first) at native μ1 0.80/0.83; P(MPC first) native μ1 0.15/0.16. μ2-coll: 2 s +0.077 [−0.012, +0.165]; native +0.006 [−0.090, +0.104].
- OP3b (200 states) spread fraction (collision outcome): 2 s 0.865 (μ1) / 0.925 (μ2); native 0.135 (μ1) / 0.200 (μ2). R2 (μ1-coll < 0.20) PASS; the μ2-coll arm sits exactly at 0.20. 7-bank was 0.15–0.18. Progress-outcome spreads are 0.79–1.00 at both holds (continuous outcome; not the registered criterion).
- OP4 spread (μ1-coll): 2 s 0.923; native 0.762 → R3 PASS.
- Bank usage: MPC chose a new primitive (8/9/10/11) at 76/168 OP4 and 106/200 OP3b states; carry-audit: stale-direction choice would have differed at 16 OP4 / 3 OP3b states (resets were necessary).
- Reading per the registered rule: C3 is narrowed. What survives: (i) the counterfactual regret order of the four analytic planners is not stable across protocols — the hold that agrees with the closed loop under the 7-primitive bank (native) disagrees under the 11-primitive bank, and vice versa — so the proxy's agreement must be checked per protocol, not assumed for either hold; (ii) the closed-loop reference order is bank-invariant; (iii) OP3b native non-discriminability and OP4 native discriminability are bank-robust (R2, R3). What is dropped: "the deployed hold restores the correct order" as a general statement; "extended holds mis-rank the freezing planner" becomes bank-conditional. No new experiments; experiment line frozen as decided 2026-11-20.
- Files: isaac/results/c3_bank11_op4.json, c3_bank11_op3b.json, c3_bank11_cl_op4.json (local + A10); replay check PASS (above).
- Paper updated for the C3-B result (2026-11-21 03:30 UTC), official pdflatex build, main 10 pp (body ends p8, references p9–10), supp 14 pp, 0 errors, submission/ refreshed, fonts embedded, no identity strings:
  - Abstract: hold sentence now bank-conditional ("which action hold ranks planners as the closed loop does depends on the candidate bank ..."). Intro: Fig 1 caption and C3 contribution rewritten ("neither hold is a safe default"); Fig 1 panel A redesigned to five columns (7-bank 2 s / 7-bank 0.5 s / closed loop / 11-bank 2 s / 11-bank 0.5 s, freezing planner last in 0% / 97% / ref / 77% / 2%), panel B adds the two 11-bank native bars (OP3b 14%, OP4 76%); fig1_rank.py reads c3_bank11_* files and asserts the closed-loop order is identical under both banks.
  - RQ3: new 11-bank paragraph (closed-loop order, 77–86% / γ +0.67 / +0.16 [+0.07, +0.25] at 2 s; within 0.04, last 2%, first 80%, γ −0.33 at native; "registered reversal criterion fails on the denser bank"; stable = closed-loop order + discriminability verdicts); OP3b sentence adds 14% (μ1) and 20% (μ2); Table 3 (was Table 4; the budget table moved to the supplement as Table S24) gains rows "11: 20 steps" and "11: 5 steps" for γ and P(reactive last). REMOVED the mechanism clause "because a long hold followed by a competent continuation does not penalize freezing" (contradicted by the 11-bank arms) and the same clause in Related Work ("when a competent continuation policy hides a freezing planner's failure" → "how the scoring hold and candidate bank change that order").
  - Discussion: summary-table protocol row and Conclusion now bank-conditional; Limits: "bank composition tested only by subsets, not by a denser bank" → "a denser bank reversed which hold agreed with the closed loop, mechanism unidentified"; "primitive bank fixed, sensitivity untested" dropped (now tested).
  - Supplement: new paragraph "Action-bank robustness experiment C3-B" (design, criteria, reading rule, integrity checks incl. 528-branch replay, full 8-arm numbers, R1 FAIL / R2 PASS / R3 PASS, reading); subset-audit paragraph's last sentence updated; "main Table~4" → "main Table~3" (3 sites).
  - Page budget trims (no claims changed): budget table → supplement; shorter Table 4 labels/rows; RQ3 joint-resampling and MPC-first clauses shortened; intro prior-work paragraph compressed; RQ1 VO sentence and Fig 3 caption shortened; RQ2 FOV and horizon sentences shortened; Fig 1 height 1.95 in; Fig 7 at 0.6 columnwidth.
- Experiment line FROZEN for ICAPS (advisor decision 2026-11-20). A10 idle after 00:55 UTC; all C3-B results and logs copied locally (isaac/results/c3_bank11_*.json, isaac/results/logs_c3b/); md5 verified. Instance to be terminated by the user via the Lambda console.
- 2026-11-21 decision (advisor, after reviewing main(20261121-022417).pdf = submission/main.pdf): keep this version as the submission candidate, C3-B disclosure included (abstract bank-conditional sentence, five-column Fig 1, RQ3 paragraph "registered reversal criterion fails on the denser bank", Table 3 rows, Limits, supplement paragraph). No further narrative changes; "R1 failed" is not to be emphasized in abstract or conclusion (it is not); no mechanism for the reversal is claimed (none is). The option of omitting C3-B from the paper was raised and rejected (selective reporting; paper's own negative-results commitment). No new experiments.
- 2026-11-21 advisor pre-submission fixes applied: (1) main RQ3: 11-bank 2-s frequency now reported per arm (primary μ1/collision 77% vs 2%; other three arms 34–86% and 2–70%) — the earlier "77–86%" omitted the μ2/collision arm (0.34); (2) supp rotation-audit sentence now labels +0.065 as the recorded-choice value and +0.077 as the corrected value used everywhere (no table used 0.065); (3) supp state contract enumerates all eight scalars (8 + 4×6 = 32, matches state.py); C3-B primitives restated as multiples of the speed cap (bridge.py: v *= speed_cap; w unscaled): 0.9/0.6/0.15 v_max, ±0.45 rad/s; (4) supp HIL paragraph now references Table S24 (budget table) instead of "main Table 2"; other "main Table" refs verified against the renumbered main (T1 audit, T2 residual closed-loop, T3 protocol, T4 summary); (5) summary-table protocol row marked C/E; Fig 1 caption adds "lines track planner identity across independently ranked columns". Rebuilt; submission/ refreshed.
- 2026-11-21 framing (advisor): abstract's "Most importantly ..." replaced by "Finally ..." plus a closing sentence naming the three experimentally grounded checks (physical opportunity, decision relevance, evaluation validity); Discussion gains \paragraph{Three diagnostic conditions for realized predictive planning value} (advisor's text, lightly compressed; "observed failure modes, not sufficient conditions or a predictive law"); Conclusion folded into it ("reproducible diagnosis ..., not a theory of when lookahead pays"). No proposition; no experiments. Page budget held by shortening Limits and summary-table wording; body ends p8; submission/main.pdf refreshed. Note: RQ1's low out-of-fold R² concerns predicting lookahead gain from physical descriptors, not the estimability of prediction-error bounds (future work).
- 2026-11-21 advisor narrative round (Special Track framing): abstract first sentence now opens on embodied agents (inertia, observation recency, computational latency); intro's three-level sentence replaced by the bridge sentence that places RQ2 (sensing, computation) in the framework, and the duplicate "Additional lookahead improves the last only when..." sentence removed; Discussion ends on the empirical-framework sentence instead of "not a theory". CORRECTION: main RQ3 said the 11-bank native-hold regrets lie "within 0.04"; the means are 0.357/0.387/0.381/0.321 (spread 0.065) → now "within 0.07 of one another with every pairwise interval spanning zero" (cluster-bootstrap pairwise 95% intervals, native/μ1/collision: MPC−DWA −0.030 [−0.084, +0.023]; MPC−VO −0.024 [−0.076, +0.024]; MPC−reactive +0.036 [−0.041, +0.108]; DWA−VO +0.006 [−0.012, +0.028]; DWA−reactive +0.065 [−0.006, +0.136]; VO−reactive +0.060 [−0.006, +0.124]). Limits: first sentence (physical variables do not predict the gain) dropped as duplicate of the summary-table RQ1 row; "and one mis-ordered pair" dropped. Body ends p8; submission/main.pdf refreshed. Figure 1 swap with the physics figure considered and not done (advisor: not required).
- 2026-11-21 Figure 1 redesign (advisor, Special Track framing): new fig/fig1_story.py → fig1_story.pdf, three panels "Where predictive value is lost in embodied planning": (A) opportunity −0.05 → +0.77 (Table 1, OP2 10 Hz vs OP4 2 Hz, hold-aware VFH reference); (B) realization 0.00 → 0.48 (OP3b fresh block, scalar-risk head vs residual-free CV + geometric scoring through the same selector); (C) validity 97% → 2% (OP4 native hold, μ1/collision, 7 → 11 primitives; caption states the 11-bank regrets are not reliably separated and that the closed-loop order is unchanged). Numbers quoted from the paper's tables, not recomputed. Caption ends "three complementary diagnostic checks, not a universal predictive law". The former rank figure (fig1_rank.pdf) moved to the supplement as Figure S2 with its original caption; intro C3 bullet now cites Fig. 1C; supplement reference "main Figures 1 and 7" → "main Figure 7, Figure S2". Main figure count unchanged (7); body ends p8; main 10 pp, supp 14 pp; submission/ refreshed (main and supp); fonts embedded; no identity strings.
- 2026-11-21 Figure 1 v3 (user: icon version not compelling enough vs. top-venue teasers): fig/fig1_story.py rewritten as scene + three data panels. Left: crop of the Isaac funnel screenshot (fig/isaac_funnel_crop.png, panel b of fig/isaac_scene.png) with robot/hazard labels. (A) crossover lines, Table 1 values (MPC 0.70→0.85, hold-aware VFH 0.75→0.08; gains −0.05, +0.77; hard-coded with provenance comment). (B) bars from isaac/results/c1_p1.json (RH 0.00, R0 0.48, S1d 0.496; +0.48 [+0.42, +0.54] annotation; "learned residual on top: no detectable gain"). (C) bars P(reactive last) computed from exp_b_op4_native.json (0.973) and c3_bank11_op4.json (0.019), same bootstrap as fig1_rank.py, with "closed loop: last in 100%" reference line and "regrets not separated" note. Caption adds the scene sentence. Rebuilt; body ends p8; submission/main.pdf refreshed.
  - v3 final: figure height 2.15 in; caption (B)/(C) compressed to hold the page budget (no number changes); page 2 render checked; body ends p8; submission/main.pdf refreshed 2026-11-21.
- 2026-11-21 Figure 1 v4 (user: v3 still too academic): narrative teaser. Left: top-view schematic of the funnel (walls, two boxes, 1.5 m gap, robot at 1.8 m/s, hazard coming through the gap); two illustrative futures for one action held 0.5 s — reactive keeps 'forward' and meets the hazard, lookahead brakes, lets it pass, goes through; labelled "schematic: trajectories illustrative, every number measured". Right: three cards with big numbers and plain-language one-liners: (1) −0.05 → +0.77 (Table 1), (2) 0.00 → 0.48 (c1_p1.json), (3) 97% → 2% (bootstrap from exp_b_op4_native.json / c3_bank11_op4.json), each with its caveat (same physics; residual adds nothing; closed-loop order unchanged, regrets not separated). Screenshot inset dropped (collided with labels). Caption updated ("schematic; trajectories illustrative, numbers measured"). Body ends p8; submission/main.pdf refreshed.
  - v4 final: figure 2.2 in; caption shortened ("schematic trajectories; every number measured"; "three diagnostic checks, not a predictive law"); body ends p8; submission/main.pdf refreshed.
- 2026-11-21 Algorithm 1 "Realized-lookahead audit" (advisor-approved, user request to distil C1–C3 into an overall procedure; no new data, no theory, no new equations). Discussion: the "Three diagnostic conditions" paragraph replaced by an `algorithm` float (packages algorithm+algorithmic, tlmgr usermode) with three gates reported INDEPENDENTLY (no early termination; "a negative G1 does not imply a negative G2"; a pass means only that the failure was not detected under c): G1 physical opportunity (paired closed loop, Eq. 1, bootstrap interval → supported / not established), G2 decision realization (fraction of decision states whose chosen action changes + paired contrast with equivalence margin → increment / equivalent / inconclusive), G3 evaluation validity (distinct-outcome fraction vs pre-set threshold + rank agreement with closed loop → informative / uninformative / unresolved). "An audit procedure" paragraph maps each gate to the evidence: G1 −0.05→+0.77 (Table 1); G2 residual changed the action on 11/200 states (sec 6, residual-only control), two of three heads passed equivalence, interface +0.48; G3 native hold 14–20% distinguishable at OP3b on both banks, OP4 hold agreement changed with the bank (Table 3) — discriminability verdict bank-stable, agreement verdict not. Ends: "empirical framework, not a universal law" + folded future-work sentence (online estimators of opportunity/relevance and environments where learned prediction beats analytic extrapolation do not exist in these data). Abstract: "three experimentally grounded checks" → "offline three-gate audit procedure … each gate reported independently"; "decision relevance" → "decision realization". Intro: Fig 1 caption "These are the three gates of the audit in Algorithm 1, not a predictive law"; contributions add one sentence. Page budget: summary Table 4 ("What each question changed") REMOVED (content subsumed by the audit paragraph; source kept in scratchpad old_table4.tex); Fig 7 width 0.6→0.4 columnwidth and caption shortened; Table 3 caption shortened; RQ3 trims (hold-sensitive-pairs parenthetical, "scalar-risk last under both" duplicate, bank-stable sentence compressed); Limits compressed. Accuracy fix: RQ3 OP3b sentence now "at or below the pre-registered 20% threshold" (11-bank reactive-continuation spread is 0.200, at the threshold). No number changed. Build 0 errors, body ends p8 (References p9), 10 pp; submission/main.pdf refreshed; fonts embedded; identity strings 0. ECLP/CADRL scheduler NOT added (unvalidated; Learned WM branch never beneficial in these data) — next-paper material only.
- 2026-11-24 proofreading round (advisor): Fig 7 restored to 0.6 columnwidth (0.4 was illegible), paid for by RQ2 trims (section lead-in, Fig 4(a) duplicated reading, Fig 4/Fig 5 captions, one parenthetical) — coverage, budget and data-matched-control evidence untouched. Algorithm 1 criteria tightened: G1 supported only if the interval's LOWER bound exceeds zero, 'negative' if the upper bound is below zero, else not established; G2 reports increment OR loss when the interval excludes zero, 'equivalent' only when the equivalence test passes, else inconclusive. Fig 1 card 2 sub-line corrected: two prediction–evaluation interfaces through one selector (learned scalar-risk head vs. constant-velocity prediction scored by the planner's geometry), no longer 'the same prediction scored two ways'; fig1_story.py re-run (P(last) 0.973/0.019, P1 0.00/0.48/0.496 unchanged). Table 4 stays removed. No new theory, formulas or results. Build 0 errors, body ends p8, 10 pp; submission/main.pdf refreshed; fonts embedded; identity strings 0.
- 2026-11-24 Figure 1 v5 (advisor spec: scientific three-panel, no infographic cards): new script fig/fig1_three.py → fig/fig1_three.pdf (7.0×2.5 in, \textwidth figure*). A (45% width, slope chart): Table 1 audit, MPC 0.70→0.85, hold-aware VFH 0.75→0.08, gains −0.05 [−0.18,+0.08] and +0.77 [+0.68,+0.85] (ledger Table 1 rows, 100 paired episodes/cell); legend, four endpoint labels, one bracket for +0.77. B (three bars): c1_p1.json RH 0.000 / R0 0.48 / S1d 0.496; paired R0−RH recomputed by episode bootstrap in the script = +0.480 [+0.420,+0.540] (matches paper); labelled as interfaces, not the same prediction scored twice; note "learned residual: no detected increment". C (2×2 heatmap): P(regret ranks reactive last), OP4, MPC continuation, collision outcome, recomputed in-script with fresh_choices: 7-bank 2 s 0.0019 (0%), native 0.9728 (97%); 11-bank 2 s 0.7746 (77%), native 0.0192 (2%); footnote: bootstrap ranking frequency not success, closed-loop order unchanged in both banks, 11-bank native pairwise CIs include 0. No Isaac screenshot inset (space). Caption replaced by the advisor's text (cites Algorithm 1); intro C3 reference "card 3" → "Figure 1C". fig1_story.py/pdf kept on disk, no longer included. Build 0 errors; body ends p8 (References now begin on p8); 10 pp; submission/main.pdf refreshed; fonts embedded; identity 0. No data or claims changed.
- 2026-11-24 Figure 2 wide (advisor: SMART-style full-width protocol figure): new script fig/fig2_protocol_wide.py → fig/fig2_protocol_wide.pdf (7.0×1.89 in, ≈4:1). Top row, left to right: 1 Environment (20 m layouts, three families, moving hazards, PhysX/2D) → 2 Shared observation contract (lidar/depth → detections → CV tracker; one bank, one selector) → 3 Paired planners (hold-aware VFH, DWA, VO, analytic MPC; learned predictors through the same selector) → 4 Paired closed-loop value (same seeds, actions held for τ_decide, Δ = success difference with episode-bootstrap interval, Eq. 1). Bottom row: RQ1 physical execution (commitment/replan interval 0.1 vs 0.5 s, hazard speed, reference planner), RQ2 sensing & compute (FOV/recency, C≈K·f, Jetson latency, label horizon), RQ3 decision & evaluation (interface, counterfactual hold 2 s vs native, bank 7 vs 11), dashed connectors to the stage each perturbs; the Edge-budget stage of the old figure is now one RQ2 item. The figure* block moved from sec/3_framework.tex to the top of sec/2_related.tex so it lands on page 3 top (label fig:framework unchanged); caption = advisor's text + "(bottom row: the variations behind RQ1–RQ3)". Page budget paid by: Fig 1 caption first sentence dropped; framework "Task and execution protocol" (slow-processor clause; Isaac apparatus sentence) and the Holm sensitivity sentence compressed. Old fig2_framework.py/pdf kept on disk, no longer included. Fig 7 untouched. Build 0 errors; body ends p8 (References p9); 10 pp; submission/main.pdf refreshed; fonts embedded; identity 0. No data or claims changed.
- 2026-11-25 pre-submission check + Figure 2 final round (advisor). Figure 2: stage 2 now "Shared contract … same observation and execution contract for all" (no longer claims one bank/one selector for every planner — the reactive instrument chooses among scan headings); stage 3 says learned predictors use the MPC's bank and selector; stage 4 split into two outputs (closed-loop value: paired success, collisions, CIs / counterfactual validity: branches, regret, ranking agreement; RQ3 connector points at it); footer now "closed-loop contrasts use paired seeds; counterfactual statistics use episode-cluster bootstrap intervals"; height 1.89→2.18 in (+15%), box text 5.7→6.3 pt. Related Work sentence corrected the same way ("our instruments share one observation and execution protocol, the learned interfaces share the analytic planner's action bank and selector…"). Figure 1 panel A footer adds the strong-baseline qualifier from Table 1: vs DWA/VO +0.06/+0.15 → +0.38/+0.44. Bibliography: all 41 cited keys resolve, 0 bibtex warnings; verified online and corrected: zhai2025worldinworld → Zhang, Jiahan et al. (17 authors), ICLR 2026, arXiv:2510.18135 (first author was wrong); teng2025residuals → "Teng, Si Heng", CMU, Technical Report CMU-RI-TR-25-80, August 2025; bruce2024genie full 25-author list; wang2026drpe, yu2026howshould, adwm2026, wei2026distinguish, kulathunga2024residual, budd2024stop confirmed; venue names normalised (NeurIPS/ICML/ICRA/AISTATS/CVPR spelled out). Page budget trims: Reproducibility parenthetical, Related-Work metareasoning clause, Discussion future-work sentence and one G3 clause, framework "evaluation object" sentence, Fig 2 caption. Page-1 note: the kit's anonymised-submission notice sits ~0.5 in below the text block whenever a figure* is pending from page 1 (reproduced with a minimal document using the unmodified aaai2027.sty; no overfull without a pending figure*); not caused by our preamble; left as is for the anonymous submission. Checks: main 0 errors, body ends p8, References p9, 10 pp; supp 0 errors, 14 pp, no citations; fonts embedded in both; identity strings 0 in both; no URLs; no leftovers of Table 4 / "card" / "three diagnostic". submission/main.pdf + supp.pdf refreshed 2026-11-25.
- 2026-11-25 advisor round: audit as a through-line. Title → "When Does Lookahead Pay? An Execution-Grounded Audit of Predictive Planning" (main + supp). Contributions gain C4 — Execution-grounded planning audit (offline three-gate audit, Alg. 1; stated as an evaluation procedure induced by the results, not a new planning algorithm, transfer untested). Algorithm 1 stays in Sec. 7 (derived from RQ1–RQ3, not pre-validated). Figure 2: rows narrowed to x∈[2,82], new dashed right column "Offline audit (Algorithm 1)" with G1/G2/G3 fed by an arrow from stage 4, footnote "evidence-driven; not a control loop"; height 2.18→2.22 in; caption adds "The resulting evidence feeds the offline audit of Algorithm 1; nothing in the figure is an online control loop." Also: RQ2 box rewrapped to fix text overflow. Page budget trims (no numbers touched): Discussion audit paragraph (gate-independence clause and "empirical framework" sentence folded; future-work sentence shortened), Related Work interface parenthetical and "our increment" sentence, intro "claim no theory" clause and C2 preamble ("original failed transfer" dropped; "provide evidence" → "show"), Sec. 3 confirmatory-test list and Reproducibility sentence, RQ2 "Three qualifications" enumeration. Grammar: "which action it leads a planner to choose". Build (official pdflatex): main 10 pp, body ends p8, References p9–10, 0 errors; supp 14 pp, 0 errors; fonts embedded, identity strings 0. submission/{main,supp}.pdf refreshed. Previous Fig 2 script kept as fig/fig2_protocol_wide_v1.py.bak.
- 2026-11-25 figure formats: all 8 main-text figures are vector PDFs; fig1_three.py panel C now draws the 2×2 cells as Rectangle patches instead of imshow (identical colours/values; the PDF no longer embeds any raster image) and both fig1_three.py and fig2_protocol_wide.py export .pdf/.svg/.png. Remaining raster content: Fig 3 heatmap panel (imshow grid + colourbar, paper/fig/fig3_physics.py; standard for dense heatmaps) and the Isaac screenshot isaac_scene.png in the supplement. Main rebuilt: 10 pp, body ends p8, 0 errors; submission/main.pdf refreshed.
- 2026-11-25 Figure 1 v6 (advisor "scene + one central result" layout; user: reuse the supplement's Figure 1 renders). New script paper_icaps/fig/fig1_scene.py (7.0×2.8 in): left 36% = three stacked real Isaac renders cropped to ~3.3:1 strips, copied to paper_icaps/fig/isaac_renders/ from paper/fig/isaac_renders/ — (a) top view of the corridor (top_funnel.png: Carter, mapped boxes, movers), (b) funnel close-up (funnel_closeup.png), (c) robot's 87° depth view (robot_depth_view.png); cropped only, no annotations or trajectories drawn. Right = slope chart of the Table 1 OP2/OP4 audit rows (MPC 0.70→0.85, hold-aware VFH 0.75→0.08, gains −0.05 [−0.18,+0.08] and +0.77 [+0.68,+0.85]; footer keeps the DWA/VO qualifier +0.06/+0.15 → +0.38/+0.44). Panels B/C of fig1_three (interfaces 0.00/0.48/0.50; hold×bank heatmap) dropped from Fig 1 — the same numbers remain in Table 2/Fig 7 and Table 3/Fig S2; C3 now cites Table 3 instead of Fig 1C. Caption = advisor version A ("Embodied planning under commitment and partial observability", shortened). Fig 1 is referenced from the intro ("in PhysX-based simulation (Fig. 1)") and Sec. 3. Page-budget trims (no numbers changed): caption, intro "one question per level" merged, RQ2 item wording, RQ3 lead-in, Sec. 3 Isaac apparatus sentence, RQ1 closing sentence "realized value … ranges from −0.05 to +0.77" (duplicated by Fig 1 + C1) and the OP-point parenthetical. fig1_three.py/.pdf kept on disk (unused). Build: main 10 pp, body ends p8, References p9–10, 0 errors/undefined; fonts embedded; identity 0; raster content now = three Fig 1 renders (p2, 300 dpi) + Fig 3 heatmap. submission/main.pdf refreshed.
- 2026-11-25 Figure 1 v6b (advisor: right half as a two-layer scientific panel; left renders unchanged). fig1_scene.py right half: (d) slope chart (MPC 0.70→0.85 blue solid/circles; hold-aware VFH 0.75→0.08 orange dashed/squares; x labels "0.1 s hold / OP2 · 10 Hz replanning", "0.5 s hold / OP4 · 2 Hz replanning"; legend lower-left; decorative arrow removed) + inset "Paired gain, MPC over reactive: OP2 −0.05 [−0.18, +0.08]; OP4 +0.77 [+0.68, +0.85]"; below it a secondary dumbbell strip "Gain over reference planners" (paired MPC gain, Table 1): hold-aware VFH −0.05→+0.77, DWA +0.06→+0.38, VO +0.15→+0.44 (open = OP2, filled = OP4, dotted zero line). No new numbers; figure size unchanged (7.0×2.8 in). Rebuilt: main 10 pp, body ends p8, 0 errors, fonts embedded; submission/main.pdf refreshed.
- 2026-11-25 Figure 1 v6c (advisor mock-up + reviewer checklist). Left renders now carry overlaid panel titles "(a) Corridor (top view) / (b) Funnel (close-up) / (c) Depth view (87°)" and minimal callouts naming objects in frame: Carter and the two movers in (a); Carter, mover and "1–2 m gap" in (b); "mover not in view (this instant)" in (c) — wording keeps the supplement's one-instant caveat; no trajectories. Right (d): slope chart now shows per-cell 95% Clopper–Pearson intervals computed from k/100 (MPC 0.70 [0.60,0.79], 0.85 [0.76,0.91] — identical to the ledger/Table 1 intervals; hold-aware VFH 0.75 [0.65,0.83], 0.08 [0.04,0.15] by the same rule), series dodged ±0.035 at each hold; paired-gain box moved beside the chart ("Paired gain of MPC over hold-aware VFH": OP2 −0.05 [−0.18,+0.08]; OP4 +0.77 [+0.68,+0.85]); bottom strip is a two-column bar table "Gain over reference planners" (OP2 | OP4: VFH −0.05/+0.77, DWA +0.06/+0.38, VO +0.15/+0.44). Caption replaced by the advisor's concise version ("(a–c) … (d) … comparisons against DWA and VO show that the gain also depends on the reference planner. These contrasts motivate execution-grounded evaluation of predictive planning."). No new numbers beyond the CP intervals of already-reported rates. Build: main 10 pp, body ends p8, 0 errors/undefined; fonts embedded; identity 0; submission/main.pdf refreshed.
- 2026-11-25 response to the mock CVPR-style review (advisor triage; no new experiments, no retraining). Self-containment: Sec. 3 now states that no planner consumes images (16×16 lidar occupancy grid + tracked hazard slots; the 87° depth camera only validates the FOV masks, agreeing within 0.02), gives the three recurring operating points inline (OP2 1.8/0.4 m/s, 0.8 m/s², 10 Hz; OP4 same at 2 Hz; OP3b 0.6/0.9 m/s, 3.0 m/s², 10 Hz; shared corridor, two movers, 8 m detection range), defines ΔG / Risk / C(a) with λ_r=3.0, λ_c=0.3, states the reference-planner parameters (VFH reaction 0.15 s + hold, radius 0.45 m; DWA/VO on the MPC's primitives/window/feasibility) as fixed before the fresh-seed audit and identical across OPs, and describes the movers correctly (waypoint ping-pong at constant speed, curving around the robot within 1.15 m; isaac/bridge.py) instead of "yielding". Algorithm 1 moved to the end of Sec. 3 with a new "Audit protocol" paragraph (induced from Secs 4–6, not validated in advance; contrast with conventional single-protocol evaluation); Sec. 7 keeps "Audit evidence and limits" (gate→evidence mapping, G3 bank/hold specificity, no online estimators, no learned predictor beating CV here). RQ1 adds untested candidate explanations for the MPC's own 0.70→0.85 rise (fewer re-decisions under ramped actuation — the per-step planner needs an incumbency bonus; hold closer to the rollout horizon), explicitly not claimed. RQ2: braking limits given in m/s² (1.2 vs 0.6); the 120° dip noted as a −0.03 paired step within noise (n=60). Limits: residual null is not a zero-residual construction (18% validation track-error reduction at 1 s over CV; movers reverse and curve), richer hazard dynamics untested. C2/abstract: "no detected increment (two of three heads within the ±0.10 margin, the third inconclusive)". NOT done (would need new analysis/experiments or unverified citations): mechanism for the 7- vs 11-bank reversal, non-linear hazard experiment, and the reviewer's list of 2025–2026 papers (left uncited until verified). Page budget: Fig 1 2.8→2.55 in (crops re-cut, no distortion), single-column Figs 3/4/5/6 at 0.93\columnwidth (Fig 7 regret figure untouched at 0.6), RQ3 roadmap sentence and seed-block details, Holm sentence, Related-Work duplicates, abstract last sentence, confirmatory-test list, "safe-action set 57–69%" and joint-resampling sentences removed. Build: main 10 pp, body ends p8, 0 errors/undefined; fonts embedded; identity 0; submission/main.pdf refreshed.
- 2026-11-25 final consistency fixes (advisor): Algorithm 1 input line now lists "execution protocol c, pre-specified counterfactual protocols (holds, banks, continuations, outcomes), fresh seed block"; G3 re-branches under each pre-specified counterfactual protocol and reports discriminability, rank agreement, resampling uncertainty and sensitivity across protocols, with a verdict per tested protocol (reflects C3's bank-conditional result instead of fixing the deployed hold). Figure 2 stage 2 reworded: "lidar → occupancy grid + tracked hazards (CV tracker); depth view: FOV check only; one contract for all planners" (consistent with Sec. 3's no-images statement). Sec. 7 drops the now-duplicated G3 bank/hold clause ("under the stated protocols"). Small trims to absorb the longer G3 (Sec. 3 sensing sentence merged, Audit-protocol paragraph, RQ3 deployment sentence). Build: main 10 pp, body ends p8, 0 errors/undefined; fonts embedded; identity 0; submission/main.pdf refreshed. Main paper LOCKED per advisor.
- 2026-11-25 soundness round (advisor triage of the ICLR-style mock review, 6/10). Sec. 3 MPC fully specified from src/drwm/controller.py: two-phase sequences (a1 for 12 steps, then a2; 49), H=25 steps of 0.1 s, d_min = running-min clearance, infeasible below 0.38 m, Risk = clip((0.70−d_min)/0.32, 0, 1), ΔG = end displacement projected on the goal bearing capped at goal distance, C(a) = mean per-step primitive cost (0–0.10), λ_r=3.0, λ_c=0.3, incumbency +0.08 on the previous first action, stop if none feasible. Algorithm 1: G1 estimand = mean same-seed difference with a paired-bootstrap interval (not a rate interval); G2 names two contrasts (interface contrast vs residual increment) and the ±0.10 margin; G3 renamed "protocol-sensitive evaluation validity" with the 0.20 threshold, per-protocol verdicts and a "protocol-sensitive" outcome; Output = verdicts per gate and protocol. RQ1: descriptor hypothesis rewritten as "A failed physical-descriptor hypothesis" with both descriptors defined (d_commit·τ_decide in m·s; evasion deficit max(0, v_hazard/v_robot − 1), proxy for unmeasured lateral authority), pre-registered forms and leave-one-family-out splits named, framed as failed feature engineering, not a scaling law; added "the +0.77 measures baseline-dependent execution sensitivity; the MPC advantage over short-horizon predictive references is +0.35 to +0.44". RQ2 wording narrowed ("consistent with recency, not with detection failure"; "coverage rather than ensembling" with the volume-vs-coverage caveat). RQ3: regret = conditional action-discrimination diagnostic on states where the choice matters, not a closed-loop value estimator. Abstract + C1 scoped to one navigation task family. Fig 1 gain box labelled "paired bootstrap 95%". Page budget: Sec. 7 evidence paragraph compressed, Related-Work sentences merged, duplicate clauses removed, single-column Figs 3/4/5/6 at 0.88\columnwidth, Fig 2 2.22→2.08 in. Build: main 10 pp, body ends p8 (References begin on p8), 0 errors/undefined; fonts embedded; identity 0; submission/main.pdf refreshed. Not done (needs new experiments): independent validation of the audit on a second task family, non-linear hazards, velocity-free trained baseline, more planner variants for G3; reviewer's 2026 reference list left unverified/uncited.
- 2026-11-27 two wording corrections (advisor, checked against code/evidence): Sec. 3 incumbency now "favours retaining the previous first action (motion primitives only) and suppresses near-tie switching" — controller.py adds +0.08 unconditionally for seq[0]==last_action and != stop, so it is not a pure tie-breaker. Sec. 7 G2 evidence now states that the interface contrast is a closed-loop result (+0.48) and that only the residual increment was additionally diagnosed through action disagreement on 200 counterfactual states (11 changed; two of three heads equivalent to R0). Rebuilt: 10 pp, body ends p8 (References begin p8), 0 errors; fonts embedded; identity 0; submission/main.pdf refreshed.
- 2026-11-29 final pre-submission check against the ICAPS-27 CFP (icaps27.icaps-conference.org/calls/cfp and /calls/special_tracks): long paper = 8 pp + references (page 9 may hold only references/ethics) ✓ (body ends p8, References start p9); AAAI-27 kit ✓; double-blind ✓ (identity strings 0 in main and supp; no links); supplement separate PDF ≤100 MB ✓ (0.6 MB, 14 pp, title updated); reproducibility items required in the main paper: added Ubuntu 22.04, Isaac Sim 4.5.0, "versions are pinned by commit in the ledger" and a pointer to the supplement's hardware/software table (A10, Jetson JetPack 6.1 already stated; CIs/dispersion throughout). Mechanical checks: 0 errors, 0 undefined refs/cites, 0 overfull hbox, 0 "??" in both PDFs, 0 bibtex warnings, no TODO/Table 4/card leftovers, all included figure files present, supp's "main §4/§5/§6/§7, Fig. 5a, Table 3" references consistent with current numbering. Abstract 175 words. Open user actions: reciprocal-reviewing PC/SPC requirement (identify the qualifying co-author or self-nominate on EasyChair by Dec 7), abstract registration Dec 7 with the new title + long-paper category + special track, paper + supplement Dec 14 (UTC-12), do not post to arXiv between Nov 30 and Feb 26, CVPR version must not be under review elsewhere, terminate the A10.
- 2026-11-29 supplement fix: hardware/software table said "300-step limit" for Isaac episodes; no such cap exists in code (isaac/ops.py OpConfig.max_time = 120 s; bridge.py timeout = t ≥ max_time), and supp §"Isaac Sim operating points" already states the 120 s limit. Row now reads "≈40 s wall-clock per episode; 120 s simulated limit (1200 control steps)". supp rebuilt (14 pp, 0 errors), submission/supp.pdf refreshed.
