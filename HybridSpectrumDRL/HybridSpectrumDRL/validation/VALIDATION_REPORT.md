# Functional validation report

The included CSV files are **measured reduced-budget verification outputs, not manuscript results**. They demonstrate that the code paths execute, not that the original quantitative claims are reproduced.

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, CPU execution.

| Check | Outcome |
|---|---|
| `python -m pytest -q` | 13 passed (final test run) |
| Quick benchmark | 12 methods, one seed, 5 training episodes (50 slots each), 2 test episodes |
| Quick ablation | All 9 variants, same reduced configuration |
| Robustness | Hybrid across 9 conditions |
| Congestion | Hybrid across 3 congestion levels |
| Drift | Hybrid, DQN and no-adaptation variant, frozen/adaptive conditions |
| Traffic burst | Hybrid, frozen/adaptive conditions |
| CPU latency | Hybrid, 20 timed centralized decisions |
| Trace exporter | Independent occupancy traces and sample simulator trace exported |
| Plotting | CPU latency plots generated in PNG and PDF |

The benchmark and ablation CSVs were obtained before the later addition of the normalized-throughput metric to reporting; all policies and decisions are unchanged by that metric addition. The reduced-run throughput of the hybrid was 0.370 Mbps per SU with zero measured collision and violation events for this single seed, not the abstract's 9.15 Mbps. The strict safety mask and short training can produce frequent deferral. Several short-run baselines also converged prematurely to defer. These outcomes are not evidence of superiority, statistical significance, or deployment safety. With one seed, SD, CI and inferential p-values are not estimable. The full ten-seed budget, extended 3,000-episode runs, validation grid, exact historical dependency stack, Colab environment, CUDA, and embedded CPU testing were not executed. Use full configuration and independently verify the manuscript claims.
