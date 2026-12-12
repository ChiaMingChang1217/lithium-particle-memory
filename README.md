# Lithium particle memory

Code and numerical data for **Stress-assisted lithium redistribution during insertion and memory-dependent homogenization during rest in swelling spherical particles**, by Chia-Ming Chang and Xu Zhang.

## Read the results

- `paper_ICHMT/analysis/all_points.csv` contains 801 paired elastic parameter conditions. The production archive contains 1,602 standard and 64 refined calculations.
- `paper_ICHMT/analysis/coupling_mechanism/` contains matched-time histories and radial flux decomposition. `paper_ICHMT/ml/` contains the split labels, predictions, errors and stored model coefficients.
- `paper_ICHMT/revisions/matched_time_801.csv` and `peak_sampling.csv` give common-time endpoint stresses and peak-field sampling results.
- `paper_ICHMT/revisions/scan_*.csv` contains the 45 viscoelastic and three elastic natural-history trajectories. `memory_*.csv` contains the concentration-recipient and memory-donor experiments. `rest_times.csv` gives first crossings of 10% and 5% remaining variance in seconds. A missing crossing is censored at the end of observation.
- `finite_model.py` and `visco_model.py` implement the spherical elastic and two-branch viscoelastic problems. No experimental material calibration is implied.

## Reproduce

Run from the repository root. For numerical post-processing use Python 3 with NumPy, SciPy and Matplotlib. FEM reruns also require the DOLFINx environment (UFL, Basix, petsc4py and mpi4py). Use one MPI rank per case. The historical inputs and the baseline are stored under `results/ml_scans/20261115T113144_138021Z_scan`.

```sh
python restore_cases.py
python scripts/paper_reproduce.py
python paper_ICHMT/revisions/summarize_history_scan.py
python paper_ICHMT/revisions/rest_times.py
python paper_ICHMT/revisions/rewritten/figures.py
python paper_ICHMT/revisions/integrated/matched_figure.py
```

The restore script expands the 28 ZIP parts into the case directories used by the solvers. The verification script checks each archived case against its original SHA-256 record and reconstructs frozen surrogate predictions. Each case includes its input, completion record, accepted-step history and six radial field snapshots.

To repeat the natural-history scan, run `python paper_ICHMT/revisions/run_history_scan.py`. To repeat the central state exchanges, run `python paper_ICHMT/revisions/memory_exchange.py 48 320` and `python paper_ICHMT/revisions/memory_exchange.py 96 640`. For the additional coarse-grid exchanges append `--de 0.1` or `--de 10` to the 48-cell command. These reruns regenerate the corresponding CSV files. Internal stretch fields for restart are generated in memory by the solver. The `results/finite_verification/` directory contains the elastic verification tables.

## Dimensionless memory map

Run `python paper_ICHMT/revisions/run_memory_map.py` in the FEM environment to generate three matched-profile restarts for every combination of 15 Deborah numbers and five equilibrium stiffness fractions, plus four joint refinements. Run `python paper_ICHMT/revisions/analyze_memory_map.py` to reconstruct the figures and tables. In `memory_map/map_summary.csv`, missing waiting times and M denote censoring at two diffusion times. M_lower is a lower bound when any crossing is missing. In `variance_budget.csv`, rates are in inverse seconds. The unit-stretch diagnostic changes only the explicit radial mobility factor while retaining the computed gradients. The relative closure error compares a right-endpoint rate sum with the actual variance change.

## Extended observation, rate sensitivity and balance check

Run `python paper_ICHMT/revisions/run_mechanics_checks.py`, then `python paper_ICHMT/revisions/analyze_mechanics_checks.py`. The mechanics_checks directory contains the extended baseline map, the equal-dose sensitivity study and the fine early-time variance balance. Eight initially censored parameter pairs were replayed with the original charge and rest time steps and followed to ten diffusion times. For the budget diagnostic the first half diffusion time uses a sixteenfold smaller rest time step. The raw right-endpoint residual and the backward-Euler increment-corrected residual are reported separately. The earlier two-diffusion-time archive is retained for comparison.
