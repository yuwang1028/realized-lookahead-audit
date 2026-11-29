# When Does Lookahead Pay? — code, ledger and per-episode results

Anonymous release accompanying the ICAPS 2027 submission
*When Does Lookahead Pay? An Execution-Grounded Audit of Predictive Planning*.

This repository contains the 2D testbed, the Isaac Sim bridge and experiment
scripts, the analysis scripts, every per-episode result file behind the
numbers in the paper and supplement, the residual-head checkpoints used in
the closed-loop residual experiments, the figure scripts, and the full
pre-registration ledger.

## Layout

| path | content |
|---|---|
| `src/drwm/` | 2D testbed: environment, difficulty layers L0–L4, analytic planners (sampling MPC, hold-aware/hold-blind VFH, DWA, VO), learned world model and residual head |
| `isaac/` | Isaac Sim 4.5 bridge (`bridge.py`), operating points (`ops.py`), experiment drivers (`diag_week*.py`, `exp_a_*.py`, `exp_b_*.py`, `exp_c3_bank11_*.py`, `c1_audit_r0.py`, field-of-view and depth diagnostics), instance setup (`setup_instance.sh`) |
| `isaac/results/` | per-episode / per-branch JSON results of every Isaac experiment (closed-loop cells, counterfactual branches, bank-11 re-run, residual controls) |
| `results/` | 2D testbed results (two-axis sweep, factorial, ensemble/budget experiments, horizon 2×2, labels and states) |
| `ckpt/` | residual heads used in the paper: `iwm_op3b_w4` (first head) and `iwm_op3b_w5_s{1,2,3}` (three independently trained heads on the shared frozen latent) |
| `scripts/` | analysis and statistics (`exp_a_analyze.py`, `exp_b_analyze.py`, `c3_bank11_analyze.py`, `fresh_choices.py`, bootstrap/Holm utilities, training scripts) |
| `jetson/` | hardware-in-the-loop timing on Jetson Orin Nano Super |
| `paper_icaps/fig/`, `paper/fig/` | figure scripts; each regenerates its figure from the JSON files above |
| `PAPER_EVIDENCE.md` | the pre-registration ledger: every experiment's hypothesis, pass rule and seeds, written before it ran, with the result appended afterwards (cloud instance addresses redacted) |

## Environment

```
python >= 3.12
pip install -r requirements.txt      # numpy, torch, matplotlib, tqdm
```

Isaac Sim 4.5.0 (`pip install "isaacsim[all,extscache]==4.5.0"`) on an
NVIDIA A10 (Ubuntu 22.04) is needed only to re-run Isaac experiments;
see `isaac/setup_instance.sh`. All analysis and figures run on CPU from the
stored results. Jetson measurements used JetPack 6.1 (details in the
supplement's hardware/software table).

## Reproducing the paper's numbers and figures

Figures (run from the figure directory):

```
cd paper_icaps/fig
python fig1_scene.py          # Figure 1 (Table 1 rows; renders are in the supplement)
python fig2_protocol_wide.py  # Figure 2
python fig4_information.py    # Figure 4
python fig7_learned.py        # Figure 6
python fig_regret.py          # Figure 7
python fig1_rank.py           # supplement rank figure
cd ../../paper/fig
python fig3_physics.py        # Figure 3
python fig5_compute.py        # Figure 5
```

Statistics quoted in the text:

```
python scripts/exp_a_analyze.py        # decision-level regret (Experiment A)
python scripts/exp_b_analyze.py        # native-hold protocol (Experiment B)
python scripts/c3_bank11_analyze.py    # eleven-primitive bank re-run (C3-B)
python scripts/c3_bank_subset_audit.py # bank-subset audit
```

Each script reads the JSON files it names from `isaac/results/` or
`results/` and prints the point estimates and bootstrap intervals that
appear in the paper. `scripts/fresh_choices.py` applies the recorded
rotation-direction correction described in the supplement.

## Seeds and protocol discipline

Seeds are explicit integers: development blocks `2e6+ep`, the held-out
block `1e6+ep`, Experiment A/B behaviour episodes `5e6+100…149`. Each
held-out sub-block serves one pre-registered test; failed tests are kept
in the ledger and in the results directory. Closed-loop contrasts are
same-seed paired; counterfactual statistics use episode-cluster
bootstraps. The ledger records, for every experiment, the registration
entry (hypothesis, pass rule, seeds) and the result entry.

## Re-running experiments

Isaac Sim experiments are launched with the drivers in `isaac/`; each
takes an operating point (`--op`) and a seed offset and writes its JSON
into `isaac/results/`. 2D experiments are driven from `scripts/`. Exact
command lines and the order in which experiments were run are recorded
in `PAPER_EVIDENCE.md` next to each entry.

## License

MIT (see `LICENSE`).
