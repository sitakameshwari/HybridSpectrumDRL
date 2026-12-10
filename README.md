https://zenodo.org/records/25062384

https://github.com/sitakameshwari/HybridSpectrumDRL

# HybridSpectrumDRL

HybridSpectrumDRL simulates adaptive spectrum management in cognitive radio networks. It combines a discrete-time simulator with a PyTorch implementation of model-free Double DQN, a two-layer LSTM occupancy predictor, three-step planning, reliability-aware fusion, multi-objective rewards, centralized interference-aware action masking, and online fine-tuning. No external dataset, NS-3, radio hardware, or internet service is needed to generate data or run experiments.

## Quick start

Python 3.10+ is recommended. The included functional tests were run using Python 3.13.5, PyTorch 2.10.0+cpu, and NumPy 2.3.5. Install a suitable CPU/CUDA build of PyTorch for your platform before running if necessary.

    python -m venv .venv
    # Linux/macOS: source .venv/bin/activate
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m pytest -q
    python run_experiments.py --mode quick --device cpu --output outputs/quick

Use `--device auto` (default) to select CUDA if available. The quick profile is a functional check, not a research-quality training budget. The included Colab notebook shows an equivalent workflow.

## Experiments

    # Main 12-method, ten-seed study (large compute requirement)
    python run_experiments.py --mode full --output outputs/full --device auto
    # Ablations, using the same output directory to reuse trained checkpoints
    python run_experiments.py --mode full --experiment ablation --output outputs/full --resume
    # Robustness, congestion, drift, burst, latency, extended training
    python run_experiments.py --mode full --experiment robustness --output outputs/full --resume
    python run_experiments.py --mode full --experiment congestion --output outputs/full --resume
    python run_experiments.py --mode full --experiment drift --output outputs/full --resume
    python run_experiments.py --mode full --experiment burst --output outputs/full --resume
    python run_experiments.py --mode full --experiment latency --output outputs/full --resume
    python run_experiments.py --mode full --experiment extended --output outputs/full --resume
    # Optional matched-safety control experiment (separate output)
    python run_experiments.py --mode full --matched-safety --output outputs/matched
    # Optional validation-only search over reward weights and baseline learning rates
    python run_experiments.py --mode development --experiment tune --methods hybrid dqn --output outputs/tuning
    # Selected methods/seeds and a shorter custom workload
    python run_experiments.py --mode development --methods hybrid dqn ddqn --seeds 0 1 --output outputs/dev
    # Rebuild plots without retraining
    python run_experiments.py --plot-only outputs/quick/benchmark
    # Export example occupancy traces
    python generate_traces.py --mode quick --output outputs/traces

`--experiment all` runs the benchmark, ablations, congestion, robustness, drift, burst, latency, and extended experiment in sequence; validation tuning is separate. `--methods` can restrict any applicable experiment. `--config <yaml>` applies known-key overrides to the chosen profile. Use `--episodes`, `--slots`, `--test-episodes`, `--seeds`, and `--no-plots` to adjust runtime. Full mode requires substantial computing resources: 1,000 episodes × 500 slots × ten seeds per learning method, plus 100 test episodes and separate sensitivity experiments. The extended profile uses 3,000 episodes and defaults to a representative six-method subset; specify other methods explicitly. CUDA acceleration does not eliminate the CPU simulation workload. `--resume` reuses completed, fingerprint-matched method/seed checkpoints; interrupted individual training runs restart from the beginning. Use separate output paths for different profiles or config variants. Checkpoints are intended for locally created trusted files only.

## Model and simulation configuration

The default observation vector is 56 values (48 occupancy-history values, six SINR values, normalized queue length, prior collision). Actions 0–23 encode channel-major combinations of 0.5, 1, 2 and 3 W; action 24 defers. The DDQN is 56–256–256–25 (86,809 parameters); the two-layer 128-unit LSTM has 202,502 parameters in standard PyTorch, including the six-output layer. The planning branch recursively reapplies the predictor to a rolling history, discounts expected rewards across three steps, and assigns zero to defer. Running statistics standardize both action-value branches during training. The fusion weight is `clip(error_ema / (error_ema + 0.10), 0.1, 0.9)`, with EMA factor 0.9. The safety mask accounts for aggregate estimated interference from already allocated SUs and busy probability \<=0.5. The physical limit is -90 dBm and the mask limit -93 dBm. All interference is summed in watts. The simulator distinguishes estimated and actual interference.

The full profile uses six channels, six SUs by default, 10 MHz per channel, 500 m square, Rayleigh fading, Poisson eight packets per slot, 1,500-byte packets, queue capacity 200, 10 ms slots, 200,000 pre-training slots and 20 LSTM epochs, DDQN 100-episode warm start, prioritized replay (100,000 entries, alpha 0.6, beta 0.4–1), mini-batch 64, gamma 0.95, target copy every 1,000 Q updates, epsilon 1–0.05 over 400 episodes, learning-rate halving every 300 episodes. Fine-tuning uses a recent 2,000-transition buffer, learning rate 1e-5, and updates every 50 network slots. Seeds 0–9 are training seeds and 100–109 are unseen evaluation seeds. Seed 999 is reserved for validation, with separate pre-training validation traces.

## Comparison methods and ablations

| **CLI name**     | **Method**                                                                               |
|------------------|------------------------------------------------------------------------------------------|
| `hybrid`         | Reliability-aware DDQN–LSTM planning                                            |
| `random`         | Random active channel/power allocation, defer if no active action                        |
| `heuristic`      | Maximum estimated SINR among sensed-idle channels                                        |
| `q_learning`     | Tabular Q-learning on current sensed occupancy bits                                      |
| `dqn`, `ddqn`    | DQN / Double DQN                                                                         |
| `a2c`, `ppo`     | Advantage actor–critic / clipped PPO                                                     |
| `drqn`           | LSTM-based recurrent Q-learning over the eight-slot history                              |
| `predictive_dqn` | DQN with occupancy prediction appended to its input                                      |
| `dyna`           | Dyna-style DQN with additional model-generated expected-reward and occupancy transitions |
| `ppo_lagrangian` | PPO with a cost critic and nonnegative dual penalty                                      |

Ablations: `mf_only`, `mb_only`, `fixed_fusion`, `inverted_fusion`, `no_safety`, `no_pretrain`, `no_adapt`, `no_per`, and the full `hybrid`. `no_adapt` has the same training as the hybrid; its distinguishing effect is evaluated in drift/burst tests. In the model-free-only ablation the LSTM remains available for the safety mask, not for planning-based decision scores. `--matched-safety` supplies the predictor-based mask to baselines as an additional control; default baselines are unmasked except for physical empty-queue handling.

## Experimental outputs

Each experiment produces CSV files under its output folder: `episode_metrics.csv`, `seed_metrics.csv`, `summary.csv`, and (where appropriate) `training.csv`, `pretraining.csv`, `convergence.csv`, `statistical_tests.csv`, `spectrum_trace.csv`, `slot_metrics.csv`, `recovery.csv`, or `latency.csv`. `config_resolved.yaml` and `environment.json` record the run settings and software environment. `checkpoints/` stores models, fusion statistics, and completed training logs. `figures/` contains PNG (600 dpi) and PDF versions of the available convergence, comparison, occupancy, trade-off, drift, traffic, sensitivity, and latency plots. Plots use data from the experiment CSVs. The `validation/` directory contains outputs from short verification runs.

Metrics include successful per-SU throughput, aggregate throughput, interference probability (collisions per SU-slot), conditional collision probability, constraint violation (fraction of network slots with any actual protected receiver exceeding the threshold), average power including circuit power, energy efficiency, pooled Jain fairness, spectrum utilization (successfully used idle channels / available idle channels), switching, packet drops, reward, prediction MSE, and fusion weight. Seed summaries use equal-duration episodes; Jain fairness is recomputed from pooled SU rates and energy efficiency from average throughput/power. The other rate metrics are episode means. Statistical tests use paired seed results: t-distribution confidence intervals, paired t-tests, Wilcoxon signed-rank tests, Holm corrections across reported comparisons, and paired Cohen d_z. For a single seed, SD, CI and inferential statistics are unavailable, not zero. Recovery is the first post-shift window attaining 90% of pre-shift throughput; unrecovered runs are censored. Convergence is the first sustained rolling-window throughput reaching 95% of the final reference mean. Dedicated latency benchmarks measure the complete centralized decision sweep, including forecasting and masking, on the actual CPU (and CUDA if available), excluding simulation and optimization; per-SU or embedded-device latency claims are not inferred.

## Explicit implementation assumptions and limitations

- PU transmit power is 1 W (configurable); independent uniform Tx/Rx placement is fixed per seed, minimum link distance is 1 m. Independent block fading is drawn for every link and channel. Circuit power 0.3 W is charged every SU-slot including defer. A transmission on a busy PU channel is treated as a collision and yields no delivered packets. Other SU interference is computed simultaneously for actual throughput. Throughput is packet goodput, limited by queue availability, decoding threshold and capacity, not unbounded Shannon rate. The normalized reward uses 9.6 Mbps offered-load reference with clipping and 3 W power reference. The interference penalty is the collision indicator, while actual threshold violations are reported separately and used as the constrained-baseline cost. No additional fairness reward is introduced. Switching compares the last active channel, and first transmission/defer has no switching penalty.
- Timing: history ends at the latest reported *previous* slot; the first forecast targets the slot about to be scheduled. With extra report delay the forecast is advanced accordingly, and feedback compares the stored one-step prediction to the next available sensed report (not hidden ground truth under imperfect sensing). Current CSI reports are permitted in the perfect-CSI condition; delayed CSI uses older independent fading. Latest observed occupancy and prior SU allocations estimate SINR and planning rates. The safety rule uses the actual target-slot forecast. For time-varying tests, episode 140 (one-indexed) begins the changed PU regime; traffic burst slots 90–149 (zero-indexed) have double arrivals. The congestion study evaluates medium-trained models at different user counts without retraining. Periodic traffic is an additional sensitivity scenario. Exact recursive rolling-window inference is used, rather than assuming a fixed H+K computational cost.
- The 100-episode model-free warm start is included in the 1,000-episode budget and is unmasked; the joint stage and deployment use masked exploration and exploitation where applicable. One transition per SU is added to the shared replay per slot; one optimizer-update opportunity per slot. For correct masked bootstrapping, next-action masks are recorded during the next centralized scheduling sweep, and terminal transitions do not bootstrap. Running Q statistics are updated on training/adaptation decisions entering replay; evaluation retains these statistics but continues to update causal fusion error. Frozen evaluation freezes learned parameters, not the reliability estimate. Predictor pre-training labels are generated simulated occupancy; online labels are observed reports. Fixed user scheduling order and approximate planning introduce partial observability; the implementation does not claim a full Markov state or a formal safety guarantee.
- Dyna's learned occupancy model advances the history and estimates expected reward while holding other contextual features fixed. DRQN uses a recurrent window rather than persistent hidden state across episodes. PPO-Lagrangian uses a configurable per-SU violation cost target of 0.025. The evaluation also reports the network-slot violation rate. For matched safety the same architecture and pre-training protocol is used for the mask predictor; unmasked baselines lack that additional decision constraint. Baseline policy optimization uses GAE, 20-slot rollouts, four PPO epochs and 0.2 clipping; tabular Q-learning uses a 0.1 learning rate. These are configurable where applicable.
- The optional validation grid uses a common reference reward across candidates and writes selected overrides to the tuning output. Use separate config files for method-specific tuned runs. The provided `no_per` variant uses uniform replay. Stringent -93 dBm masking and random link geometry can lead to frequent defer and lower throughput. The short validation run shows this behavior. CUDA was untested in the build environment.

## Reproducibility and project organization

`configs/` contains quick, development and full profiles. `src/environment/`, `src/models/`, `src/baselines/`, `src/training/`, and `src/evaluation/` separate the scientific components; `run_experiments.py` orchestrates runs. `tests/` contains automated tests covering physical units, Markov behavior, queue conservation, no latent-state leakage, model dimensions and parameter counts, safety, replay, all methods' training/adaptation, statistics, checkpoint restore, and end-to-end benchmark. The Colab notebook is a convenience entry point; it has not been executed in Colab itself. Seeded runs use separate environment and policy RNGs and common exogenous draws across policies. Floating-point behavior can vary by platform. Use the full evaluation and seed-level CSVs to compare methods.

This code is supplied as a research simulation, not a validated real-world radio control system. Do not operate radio transmitters based on this simulator without applicable authorization and independent safety verification.
