# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Benchmark harness for the paper *"Harnessing GPU-Acceleration in Large-Scale Process
Optimization"*. It builds one nonlinear program — a two-stage stochastic model of a
reactive absorber/flash column for CO2 capture with MEA (monoethanolamine) solvent — and
solves it three ways across increasing scenario counts:

- **JuMP/Ipopt** on CPU (HSL MA57 linear solver)
- **ExaModels/MadNLP** on CPU (HSL MA57)
- **ExaModels/MadNLP** on GPU (CUDSS linear solver)

The point of the repo is comparing build/solve times and iteration counts of these three
paths, not the chemistry itself.

## Commands

There is no test suite, linter, or build step — everything runs through Julia scripts in
the project environment.

```bash
# One-time environment setup (reproduces the exact pinned versions)
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Full benchmark: [1,10,100,1000,5000] scenarios x 3 solvers -> benchmark_table.csv
# Requires a functional CUDA GPU. Takes ~4 hours. Overwrites benchmark_table.csv.
julia --project=. flash_benchmark_table.jl

# Single ExaModels/MadNLP GPU solve on 10 scenarios + Jacobian sparsity plot
julia --project=. Exa_flash.jl

# Single JuMP/Ipopt solve on 10 scenarios
julia --project=. JuMP_flash.jl
```

To run one case with different settings, edit the constants near the top of the entry
script: `DEFAULT_SCENARIO_COUNTS` in `flash_benchmark_table.jl`, or `N_abs` (column
stages, default 10) / the `inlet_data` file / `backend` in `Exa_flash.jl` and
`JuMP_flash.jl`. When iterating interactively, prefer keeping one Julia session open
(startup + compilation dominate wall time).

Requirements: Julia 1.12.1 (the committed `Manifest.toml` matches it), an NVIDIA GPU with
working CUDA, and HSL MA57.

## Architecture

The central design invariant is **one mathematical model, two modeling backends**. The
model equations live in backend-agnostic files that both stacks call, so the JuMP and
ExaModels formulations stay in lock-step.

**Shared, backend-agnostic:**
- `constraint.jl` — every constraint *residual* as a plain Julia function (`cons_*`,
  `mole_fraction_sum`, `reaction_extent`). These take indexed arrays and return a scalar
  expression, so they compose with both JuMP `@constraint`/`@expression` and ExaModels
  `@add_con`/`@add_expr`. **Editing an equation here changes both solvers at once** — this
  is what keeps the two backends comparable. Preserve that parity.
- `helper.jl` — species table (`species_index`, 11 species), reaction stoichiometry
  (`stoich`, 5 reactions), all thermodynamic/property/enthalpy/equilibrium functions
  (`lnK`, `get_Pvap`, `get_H`, enthalpy `H_*`), and variable start/bound helpers
  (`liquid_log_*`, `vapor_log_*`, `init_LVT`, `init_mole_frac`). Also defines
  `to_backend_array`, which reads a **module-global `backend`** (used only by the Exa path).

**JuMP/Ipopt stack:** `JuMP_unit_model.jl` builds the model with `abs_x[n, c, s]`
indexing; entry point `JuMP_flash.jl`.

**ExaModels/MadNLP stack:** `Exa_unit_model.jl` builds a `TwoStageExaCore(nS)` using the
ExaModels two-stage macros (`@add_par`, `@add_var`, `@add_expr`, `@add_obj`, `@add_con`,
`EachScenario()`), then `ExaModel(c)`; entry point `Exa_flash.jl`. Solves with MadNLP —
`CUDSSSolver` on GPU, `Ma57Solver` on CPU. Input data is permuted **scenario-last**
(`scenlast2`/`scenlast3`) for GPU-friendly layout. `solve_exa_flash(...; use_schur=true)`
switches the linear algebra to the two-stage Schur-complement KKT system (see below).

**`flash_benchmark_table.jl`** wraps each stack in its own module (`JuMPFlashBenchmark`,
`ExaFlashBenchmark`) — this is deliberate: both `*_unit_model.jl` files define a
top-level `build_absorber_flash_model` / `_build_absorber_flash_model`, so they collide in
a shared namespace. It loops scenario counts × solvers, strips `@timed` compile time out
of reported build/solve seconds, and writes the CSV.

**`visualization.jl`** reorders the ExaModels Jacobian by scenario tag and plots the
block-angular sparsity pattern (`jacobian_sparsity_block_angular.png`).

### Two-stage / block-angular structure

The model is a two-stage stochastic program. The **only first-stage variable is `abs_d`**
(column diameter), which is also the objective (minimize diameter) and is shared across
all scenarios. Everything else (`abs_L`, `abs_V`, `abs_T`, `abs_log_x`, `abs_log_y`,
`abs_xi`) is second-stage, replicated per scenario. In ExaModels this shows up as
`var_scen`/`con_scen` tags where `0` means first-stage and `s>0` means scenario `s`; the
Jacobian is block-angular with `abs_d` as the single linking column.

### Two-stage Schur-complement solver (`use_schur`)

The pinned MadNLP `schur-design-constraints` branch adds a structure-exploiting KKT
system, `SchurComplementCondensedKKTSystem` (CPU) / `GPUSchurComplementCondensedKKTSystem`
(GPU, in the MadNLPGPU CUDA extension). Instead of one monolithic factorization it factors
each scenario block independently and forms the first-stage step from the Schur complement
`S = S_dd − Σ_k C_dk A_kk⁻¹ C_dk'`. On GPU the `nS` scenario blocks are a single *batched*
cuDSS factorization — the decomposition the paper is about.

`solve_exa_flash(built; use_schur=true)` selects it: on GPU `linear_solver=CUDSSSolver`
(required — scenario blocks and the complement are both cuDSS); on CPU it uses
`MumpsSolver`. `flash_benchmark_table.jl` runs it as a fourth configuration alongside plain
GPU CUDSS (the `exa_gpu_schur_*` columns), and `Exa_flash.jl` has a `use_schur` toggle.

Key facts when working with this path:

- **Dims auto-detect from the model tag.** The `TwoStageExaModel` already carries
  `nscen`/`var_scen`/`con_scen`, so MadNLP recovers the partition automatically. Do **not**
  pass explicit `schur_opts(; ns, nv, nd, nc)` for these models — those dims assume a
  contiguous `[v_1…v_ns, d]` layout, but ExaModels orders variables scenario-last within
  each `@add_var` group, so explicit dims would mis-partition the problem.
- **Equalities are relaxed automatically.** The condensed KKT system forces
  `RelaxEquality`, so every `@add_con` equality is relaxed into the barrier (needed to keep
  the per-scenario blocks and the Schur complement SPD). Don't override
  `equality_treatment`. Feasibility then holds to ~`bound_relax_factor` (defaults to `tol`).
- **Structural preconditions** — enforced by the solver's symbolic build, and identical to
  what `visualization.jl` already asserts: uniform per-scenario sparsity, exactly one design
  block (`abs_d`), and no cross-scenario coupling (scenarios link only through `abs_d`).
  Adding a non-`EachScenario()` variable makes it a second design variable; any
  cross-scenario Hessian/Jacobian entry makes the build error out.
- **cuDSS iterative refinement** defaults to `cudss_ir=5`. If a large case throws
  `CUDSS_STATUS_IR_FAILED` near convergence, pass `kkt_options` with
  `schur_scenario_opt_linear_solver` / `schur_opt_linear_solver` set to cuDSS options with
  `cudss_ir=0`.

### Model conventions worth knowing

- **Mole fractions are in log space.** `abs_log_x`/`abs_log_y` are the variables;
  `abs_x = exp(abs_log_x)` and `abs_y = exp(abs_log_y)` are expressions. Species that
  cannot appear in a phase (inerts N2/O2 in liquid; non-volatile ions in vapor) are pinned
  to a log value of `-100`.
- **Column stages have first/middle/last variants.** Mole and energy balances use
  `cons_*_first` / `cons_*_middle` / `cons_*_last` for the counter-current cascade;
  `cons_*_single` is used only when `N_abs == 1`, and the middle variant only when
  `N_abs > 2`. Both backends branch identically on `N_abs`.
- **Scenario data** lives in `data/inlet_data_<N>_scenarios.jls`, loaded with
  `Serialization.deserialize`. Each is a NamedTuple with fields `yV`, `xL`, `V_in_s`,
  `L_in_s`, `T_L_in_s`, `T_V_in_s` (one entry per scenario).

## Gotchas

- **Do not `include` both `Exa_flash.jl` and `JuMP_flash.jl` in the same Julia session.**
  They define the same top-level names and both set a global `backend`; the benchmark only
  avoids this by isolating each in a module.
- `flash_benchmark_table.jl` calls `CUDA.functional()` up front and errors if it returns
  false — the GPU path is mandatory for the full table.
- The environment is pinned to non-registry sources: **MadNLP/MadNLPGPU track the git
  branch `schur-design-constraints`**, and `ExaProcessModels` is a local path dependency
  (`../CO2_capture/ExaProcessModels`). Reproduce via the committed `Manifest.toml` rather
  than re-resolving.
- Timing numbers are machine-dependent; don't expect `benchmark_table.csv` to match across
  systems. Statuses: ExaModels/MadNLP should report `SOLVE_SUCCEEDED`; JuMP/Ipopt reports
  `LOCALLY_SOLVED` and can hit `ITERATION_LIMIT` on large cases.
