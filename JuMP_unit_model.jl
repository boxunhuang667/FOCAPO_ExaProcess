function _build_absorber_flash_model(inlet_data, N_abs=1, Q=0.0)
    helper_self_check()

    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "bound_relax_factor", 0.0)
    set_optimizer_attribute(model, "max_iter", 5000)
    set_optimizer_attribute(model, "linear_solver", "ma57")

    S = 1:length(inlet_data.yV)
    nS = length(S)
    nC_full = NSPECIES
    nCL = length(LIQUID_SPECIES)
    nCV = length(VAPOR_SPECIES)
    mb_maps = material_balance_maps()

    @assert length(species_index) == nC_full
    @assert nCL == 9
    @assert nCV == 4
    @assert NREACTIONS == 5
    @assert nS > 0 "inlet_data must contain at least one scenario."
    @assert length(inlet_data.xL) == nS "xL must have one entry per scenario."
    @assert length(inlet_data.V_in_s) == nS "V_in_s must have one entry per scenario."
    @assert length(inlet_data.L_in_s) == nS "L_in_s must have one entry per scenario."
    @assert length(inlet_data.T_L_in_s) == nS "T_L_in_s must have one entry per scenario."
    @assert length(inlet_data.T_V_in_s) == nS "T_V_in_s must have one entry per scenario."
    @assert all(length(y) == nC_full for y in inlet_data.yV) "Each yV scenario must contain nC_full species."
    @assert all(length(x) == nC_full for x in inlet_data.xL) "Each xL scenario must contain nC_full species."

    vapor_species_ids = collect(VAPOR_SPECIES)
    liquid_species_ids = collect(LIQUID_SPECIES)
    y_in_data = [Float64(inlet_data.yV[s][vapor_species_ids[k]]) for k in 1:nCV, s in S]
    x_in_data = [Float64(inlet_data.xL[s][liquid_species_ids[k]]) for k in 1:nCL, s in S]
    abs_Q = if Q isa Number
        fill(Float64(Q), N_abs, nS)
    else
        Q_array = Float64.(Q)
        if size(Q_array) == (nS,)
            repeat(reshape(Q_array, 1, nS), N_abs, 1)
        else
            Q_array
        end
    end
    @assert size(y_in_data) == (nCV, nS)
    @assert size(x_in_data) == (nCL, nS)
    @assert size(abs_Q) == (N_abs, nS)
    abs_Q_MW = abs_Q ./ W_PER_MW

    MW_VEC = Float64[MW[component] for component in LIQUID_COMPONENTS]
    @assert length(MW_VEC) == nCL

    abs_y_in = y_in_data
    abs_x_in = x_in_data
    abs_V_in = inlet_data.V_in_s
    abs_L_in = inlet_data.L_in_s
    abs_T_L_in = inlet_data.T_L_in_s
    abs_T_V_in = inlet_data.T_V_in_s

    P_abs = 108.02 / 101.325
    density = 1050.0
    u_max_G = 10.0 * 0.3048

    @variables(model, begin
        abs_L[n=1:N_abs, s in S] >= 0
        abs_V[n=1:N_abs, s in S] >= 0
        273.15 <= abs_T[n=1:N_abs, s in S] <= 400
        abs_xi[n=1:N_abs, r=1:NREACTIONS, s in S]
    end)
    @variable(model, -50.0 <= abs_log_x[n=1:N_abs, k=1:nCL, s in S] <= 0.0)
    @variable(model, -50.0 <= abs_log_y[n=1:N_abs, k=1:nCV, s in S] <= 0.0)
    @variable(model, abs_d[1:1] >= 0, start=0.64)

    for n in 1:N_abs, s in S
        set_start_value(abs_L[n, s], inlet_data.L_in_s[s])
        set_start_value(abs_V[n, s], inlet_data.V_in_s[s])
        set_start_value(abs_T[n, s], inlet_data.T_V_in_s[s])
    end
    for n in 1:N_abs, k in 1:nCL, s in S
        set_start_value(abs_log_x[n, k, s], safe_log_mole_fraction(x_in_data[k, s]))
    end
    for n in 1:N_abs, k in 1:nCV, s in S
        set_start_value(abs_log_y[n, k, s], safe_log_mole_fraction(y_in_data[k, s]))
    end
    for n in 1:N_abs, r in 1:NREACTIONS, s in S
        set_start_value(abs_xi[n, r, s], 0.0)
    end

    @expression(model, abs_x[n in 1:N_abs, k in 1:nCL, s in S], exp(abs_log_x[n, k, s]))
    @expression(model, abs_y[n in 1:N_abs, k in 1:nCV, s in S], exp(abs_log_y[n, k, s]))
    @expression(model, abs_x_Li[k=1:nCL, s in S], abs_L_in[s] * abs_x_in[k, s])
    @expression(model, abs_y_Vi[k=1:nCV, s in S], abs_V_in[s] * abs_y_in[k, s])

    @objective(model, Min, abs_d[1])

    cons_abs_MB = nothing
    cons_abs_MB_1 = nothing
    cons_abs_MB_N = nothing
    cons_abs_MB_n = nothing

    if N_abs == 1
        cons_abs_MB = (
            liquid=@constraint(model, [s in S, l in mb_maps.liquid],
                liquid_mb_single(abs_x, abs_L, abs_x_Li, stoich, abs_xi, s, l) == 0),
            shared=@constraint(model, [s in S, (l, j) in mb_maps.shared],
                volatile_mb_single(
                    abs_x, abs_y, abs_L, abs_V, abs_y_Vi, abs_x_Li, stoich, abs_xi, s,
                    l, j,
                ) == 0),
            vapor=@constraint(model, [s in S, j in mb_maps.vapor],
                vapor_mb(abs_y, abs_V, abs_y_Vi, s, 1, j) == 0),
        )
    else
        cons_abs_MB_1 = (
            liquid=@constraint(model, [s in S, l in mb_maps.liquid],
                liquid_mb_first(abs_x, abs_L, stoich, abs_xi, s, l) == 0),
            shared=@constraint(model, [s in S, (l, j) in mb_maps.shared],
                volatile_mb_first(
                    abs_x, abs_y, abs_L, abs_V, abs_y_Vi, stoich, abs_xi, s, l, j,
                ) == 0),
            vapor=@constraint(model, [s in S, j in mb_maps.vapor],
                vapor_mb(abs_y, abs_V, abs_y_Vi, s, 1, j) == 0),
        )

        cons_abs_MB_N = (
            liquid=@constraint(model, [s in S, l in mb_maps.liquid],
                liquid_mb_last(abs_x, abs_L, abs_x_Li, stoich, abs_xi, s, l, N_abs) == 0),
            shared=@constraint(model, [s in S, (l, j) in mb_maps.shared],
                volatile_mb_last(
                    abs_x, abs_y, abs_L, abs_V, abs_x_Li, stoich, abs_xi, s,
                    l, j, N_abs,
                ) == 0),
            vapor=@constraint(model, [s in S, j in mb_maps.vapor],
                vapor_mb(abs_y, abs_V, abs_y_Vi, s, N_abs, j) == 0),
        )

        if N_abs > 2
            cons_abs_MB_n = (
                liquid=@constraint(model, [s in S, n in 2:(N_abs - 1), l in mb_maps.liquid],
                    liquid_mb_middle(abs_x, abs_L, stoich, abs_xi, s, n, l) == 0),
                shared=@constraint(model, [s in S, n in 2:(N_abs - 1), (l, j) in mb_maps.shared],
                    volatile_mb_middle(
                        abs_x, abs_y, abs_L, abs_V, stoich, abs_xi, s, n, l, j,
                    ) == 0),
                vapor=@constraint(model, [s in S, n in 2:(N_abs - 1), j in mb_maps.vapor],
                    vapor_mb(abs_y, abs_V, abs_y_Vi, s, n, j) == 0),
            )
        end
    end

    cons_abs_eq1 = @constraint(model, [s in S, n in 1:N_abs], rxn_eq1(abs_T, abs_log_x, s, n) == 0)
    cons_abs_eq2 = @constraint(model, [s in S, n in 1:N_abs], rxn_eq2(abs_T, abs_log_x, s, n) == 0)
    cons_abs_eq3 = @constraint(model, [s in S, n in 1:N_abs], rxn_eq3(abs_T, abs_log_x, s, n) == 0)
    cons_abs_eq4 = @constraint(model, [s in S, n in 1:N_abs], rxn_eq4(abs_T, abs_log_x, s, n) == 0)
    cons_abs_eq5 = @constraint(model, [s in S, n in 1:N_abs], rxn_eq5(abs_T, abs_log_x, s, n) == 0)

    @expression(model, abs_MEA_app[n in 1:N_abs, s in S], stage_app_MEA(abs_x, s, n))
    @expression(model, abs_H2O_app[n in 1:N_abs, s in S], stage_app_H2O(abs_x, s, n))
    @expression(model, abs_CO2_app[n in 1:N_abs, s in S], stage_app_CO2(abs_x, s, n))
    @expression(model, He_CO2_expr[n in 1:N_abs, s in S],
        get_H(abs_MEA_app[n, s], abs_H2O_app[n, s], abs_T[n, s]) / 101325.0)
    @expression(model, P_H2O_sat_expr[n in 1:N_abs, s in S], get_Pvap(abs_T[n, s]) / 101325.0)
    @expression(model, MW_avg_expr[n in 1:N_abs, s in S],
        sum(abs_x[n, k, s] * MW_VEC[k] for k in 1:nCL) * 1e-3)

    cons_abs_H2O_VLE = @constraint(model, [s in S, n in 1:N_abs],
        h2o_vle_log(P_abs, abs_log_y, abs_log_x, P_H2O_sat_expr, s, n) == 0)
    cons_abs_CO2_VLE = @constraint(model, [s in S, n in 1:N_abs],
        co2_vle_log(P_abs, abs_log_y, abs_log_x, He_CO2_expr, MW_avg_expr, density, s, n) == 0)

    cons_abs_sum_x = @constraint(model, [s in S, n in 1:N_abs], mole_fraction_sum(abs_x, s, n, nCL) == 0)
    cons_abs_sum_y = @constraint(model, [s in S, n in 1:N_abs], mole_fraction_sum(abs_y, s, n, nCV) == 0)

    cons_abs_superficial_velocity_limit = @constraint(model, [s in S, n in 1:N_abs],
        superficial_velocity_limit(abs_V, abs_T, abs_d, P_abs, u_max_G, s, n) <= 0)

    @expression(model, abs_app_Li_MEA[s in S], inlet_app_MEA(abs_x_Li, s))
    @expression(model, abs_app_Li_H2O[s in S], inlet_app_H2O(abs_x_Li, s))
    @expression(model, abs_app_Li_CO2[s in S], inlet_app_CO2(abs_x_Li, s))
    @expression(model, abs_H_liq_in[s in S], inlet_liq_enthalpy_MW((abs_app_Li_MEA, abs_app_Li_H2O, abs_app_Li_CO2), abs_T_L_in, s))
    @expression(model, abs_H_liq_out[n in 1:N_abs, s in S],
        stage_liq_enthalpy_MW((abs_MEA_app, abs_H2O_app, abs_CO2_app), abs_T, abs_L, s, n))
    @expression(model, abs_H_vap_in[s in S], inlet_vap_enthalpy_MW(abs_y_Vi, abs_T_V_in, s))
    @expression(model, abs_H_vap_out[n in 1:N_abs, s in S],
        stage_vap_enthalpy_MW(abs_y, abs_T, abs_V, s, n))

    cons_abs_energy = nothing
    cons_abs_energy_1 = nothing
    cons_abs_energy_N = nothing
    cons_abs_energy_n = nothing

    if N_abs == 1
        cons_abs_energy = @constraint(model, [s in S],
            energy_balance_single(abs_H_liq_in, abs_H_vap_in, abs_Q_MW, abs_H_liq_out, abs_H_vap_out, s) == 0)
    else
        cons_abs_energy_1 = @constraint(model, [s in S],
            energy_balance_first(abs_H_liq_out, abs_H_vap_in, abs_Q_MW, abs_H_vap_out, s) == 0)

        cons_abs_energy_N = @constraint(model, [s in S],
            energy_balance_last(abs_H_liq_in, abs_H_vap_out, abs_Q_MW, abs_H_liq_out, s, N_abs) == 0)

        if N_abs > 2
            cons_abs_energy_n = @constraint(model, [s in S, n in 2:(N_abs - 1)],
                energy_balance_middle(abs_H_liq_out, abs_H_vap_out, abs_Q_MW, s, n) == 0)
        end
    end

    variables = (; abs_L, abs_V, abs_T, abs_log_x, abs_log_y, abs_xi, abs_d)
    constraints = (;
        cons_abs_MB,
        cons_abs_MB_1,
        cons_abs_MB_N,
        cons_abs_MB_n,
        cons_abs_eq1,
        cons_abs_eq2,
        cons_abs_eq3,
        cons_abs_eq4,
        cons_abs_eq5,
        cons_abs_H2O_VLE,
        cons_abs_CO2_VLE,
        cons_abs_sum_x,
        cons_abs_sum_y,
        cons_abs_superficial_velocity_limit,
        cons_abs_energy,
        cons_abs_energy_1,
        cons_abs_energy_N,
        cons_abs_energy_n,
    )

    return (;
        model=model,
        variables=variables,
        constraints=constraints,
    )
end

function build_absorber_flash_model(inlet_data, N_abs=1, Q=0.0)
    build_timing = @timed _build_absorber_flash_model(inlet_data, N_abs, Q)
    built = build_timing.value
    return merge(built, (; build_timing=build_timing))
end

function solve_jump_flash(built; verbose=false)
    model = built.model
    variables = built.variables
    abs_L = variables.abs_L
    abs_V = variables.abs_V
    abs_T = variables.abs_T
    abs_log_x = variables.abs_log_x
    abs_log_y = variables.abs_log_y
    abs_xi = variables.abs_xi
    abs_d = variables.abs_d
    P_abs = 108.02 / 101.325
    u_max_G = 10.0 * 0.3048

    if !verbose
        set_silent(model)
    end

    solve_timing = @timed optimize!(model)

    abs_d_val = value.(abs_d)
    abs_L_val = Array(value.(abs_L))
    abs_V_val = Array(value.(abs_V))
    abs_T_val = Array(value.(abs_T))
    abs_log_x_val = Array(value.(abs_log_x))
    abs_log_y_val = Array(value.(abs_log_y))
    abs_xi_val = Array(value.(abs_xi))
    vol_flow = abs_V_val .* R .* abs_T_val ./ (P_abs * 101325.0)
    residual = vol_flow .- u_max_G * pi * only(abs_d_val)^2 / 4.0
    d_required = sqrt(4.0 * maximum(vol_flow) / (u_max_G * pi))
    d_actual = only(abs_d_val)
    objective = objective_value(model)
    status = termination_status(model)
    iterations = JuMP.MOI.get(model, JuMP.MOI.BarrierIterations())
    species_names = species_names_from_ids(1:NSPECIES)

    if verbose
        println("Termination status: ", status)
        println("Primal status: ", primal_status(model))
        println("Objective value (absorber diameter): ", objective)
        println("max signed g: ", maximum(residual))
        println("min signed g: ", minimum(residual))
        println("d required by max flow: ", d_required)
        println("d actual: ", d_actual)
        println("slack: ", d_actual - d_required)
    end

    return (;
        backend="JuMP/Ipopt",
        status=string(status),
        objective=Float64(objective),
        iterations=iterations,
        species_names=species_names,
        liquid_species_names=species_names_from_ids(LIQUID_SPECIES),
        liquid_inert_names=species_names_from_ids(phase_only_species(VAPOR_COMPONENTS, LIQUID_COMPONENTS)),
        vapor_species_names=species_names_from_ids(VAPOR_SPECIES),
        vapor_nonvolatile_names=species_names_from_ids(phase_only_species(LIQUID_COMPONENTS, VAPOR_COMPONENTS)),
        variables=(;
            abs_d=abs_d_val,
            abs_L=abs_L_val,
            abs_V=abs_V_val,
            abs_T=abs_T_val,
            abs_log_x=abs_log_x_val,
            abs_log_y=abs_log_y_val,
            abs_xi=abs_xi_val,
        ),
        diagnostics=(;
            superficial_velocity_residual=residual,
            d_required=d_required,
            d_actual=d_actual,
            diameter_slack=d_actual - d_required,
            iterations=iterations,
        ),
        solve_timing=solve_timing,
    )
end
