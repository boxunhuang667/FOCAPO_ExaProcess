using Printf

function print_timing_summary(label, timing)
    @printf("%s elapsed time: %.6f seconds\n", label, timing.time)
    @printf("%s allocations: %.3f MiB\n", label, timing.bytes / 1024^2)
    @printf("%s GC time: %.6f seconds (%.2f%%)\n",
        label,
        timing.gctime,
        timing.time == 0.0 ? 0.0 : 100.0 * timing.gctime / timing.time,
    )

    if hasproperty(timing, :compile_time)
        @printf("%s compilation time: %.6f seconds (%.2f%%)\n",
            label,
            timing.compile_time,
            timing.time == 0.0 ? 0.0 : 100.0 * timing.compile_time / timing.time,
        )
    else
        println(label, " compilation time: unavailable in this Julia version")
    end

    if hasproperty(timing, :recompile_time)
        @printf("%s recompilation time: %.6f seconds (%.2f%%)\n",
            label,
            timing.recompile_time,
            timing.time == 0.0 ? 0.0 : 100.0 * timing.recompile_time / timing.time,
        )
    end
end


# ========== Shared species and problem data ==========
const SPECIES = (:MEA, :MEA2p, :Hp, :Carbamate, :HCO3m, :OHm, :CO3_2m, :CO2, :H2O, :N2, :O2)
const LIQUID_COMPONENTS = (:MEA, :MEA2p, :Hp, :Carbamate, :HCO3m, :OHm, :CO3_2m, :CO2, :H2O)
const VAPOR_COMPONENTS = (:CO2, :H2O, :N2, :O2)

const GLOBAL_INDEX = NamedTuple{SPECIES}(Tuple(eachindex(SPECIES)))
const LIQUID_INDEX = NamedTuple{LIQUID_COMPONENTS}(Tuple(eachindex(LIQUID_COMPONENTS)))
const VAPOR_INDEX = NamedTuple{VAPOR_COMPONENTS}(Tuple(eachindex(VAPOR_COMPONENTS)))
const species_index = GLOBAL_INDEX

const LIQUID_SPECIES = Tuple(GLOBAL_INDEX[component] for component in LIQUID_COMPONENTS)
const VAPOR_SPECIES = Tuple(GLOBAL_INDEX[component] for component in VAPOR_COMPONENTS)

const MW = (
    MEA = 61.08,
    MEA2p = 62.08,
    Hp = 1.008,
    Carbamate = 121.11,
    HCO3m = 61.016,
    OHm = 17.007,
    CO3_2m = 60.01,
    CO2 = 44.01,
    H2O = 18.015,
    N2 = 28.0134,
    O2 = 31.9988,
)

# Stoichiometry matrix for reactions (9 liquid species x 5 reactions)
# Species order: MEA, MEA2p, Hp, Carbamate, HCO3m, OHm, CO3_2m, CO2, H2O
# Reactions: 1: MEA protonation, 2: HCO3- dissociation, 3: H2O dissociation, 4: Carbamate formation, 5: CO2 hydration
stoich = [1 0 0 1 0;    # MEA
    -1 0 0 0 0;    # MEA2p (MEAH+)
    1 1 1 0 1;    # Hp
    0 0 0 -1 0;    # Carbamate (MEACOO-)
    0 -1 0 1 1;    # HCO3m
    0 0 1 0 0;    # OHm
    0 1 0 0 0;    # CO3_2m
    0 0 0 0 -1;    # CO2
    0 0 -1 -1 -1]    # H2O

function species_names_from_ids(species_ids)
    return String.(Tuple(SPECIES[i] for i in species_ids))
end

function phase_only_species(phase_components, other_phase_components)
    return Tuple(GLOBAL_INDEX[component] for component in phase_components if !(component in other_phase_components))
end

function material_balance_maps()
    liquid = Tuple(
        LIQUID_INDEX[component]
        for component in LIQUID_COMPONENTS if !(component in VAPOR_COMPONENTS)
    )
    shared = Tuple(
        (LIQUID_INDEX[component], VAPOR_INDEX[component])
        for component in LIQUID_COMPONENTS if component in VAPOR_COMPONENTS
    )
    vapor = Tuple(
        VAPOR_INDEX[component]
        for component in VAPOR_COMPONENTS if !(component in LIQUID_COMPONENTS)
    )
    return (; liquid, shared, vapor)
end

function check_phase_indices()
    @assert SPECIES == Tuple(unique((LIQUID_COMPONENTS..., VAPOR_COMPONENTS...)))
    @assert length(unique(SPECIES)) == length(SPECIES)
    @assert length(unique(LIQUID_COMPONENTS)) == length(LIQUID_COMPONENTS)
    @assert length(unique(VAPOR_COMPONENTS)) == length(VAPOR_COMPONENTS)
    @assert all(component in SPECIES for component in LIQUID_COMPONENTS)
    @assert all(component in SPECIES for component in VAPOR_COMPONENTS)
    @assert all(component in (LIQUID_COMPONENTS..., VAPOR_COMPONENTS...) for component in SPECIES)
    @assert Tuple(values(GLOBAL_INDEX)) == Tuple(eachindex(SPECIES))
    @assert Tuple(values(LIQUID_INDEX)) == Tuple(eachindex(LIQUID_COMPONENTS))
    @assert Tuple(values(VAPOR_INDEX)) == Tuple(eachindex(VAPOR_COMPONENTS))
    @assert LIQUID_SPECIES == Tuple(GLOBAL_INDEX[component] for component in LIQUID_COMPONENTS)
    @assert VAPOR_SPECIES == Tuple(GLOBAL_INDEX[component] for component in VAPOR_COMPONENTS)
    @assert LIQUID_INDEX.CO2 == 8
    @assert LIQUID_INDEX.H2O == 9
    @assert VAPOR_INDEX.CO2 == 1
    @assert VAPOR_INDEX.H2O == 2
    @assert size(stoich, 1) == length(LIQUID_SPECIES)
    @assert LIQUID_COMPONENTS == (:MEA, :MEA2p, :Hp, :Carbamate, :HCO3m, :OHm, :CO3_2m, :CO2, :H2O)
    mb_maps = material_balance_maps()
    @assert Tuple(LIQUID_COMPONENTS[l] for l in mb_maps.liquid) == (:MEA, :MEA2p, :Hp, :Carbamate, :HCO3m, :OHm, :CO3_2m)
    @assert Tuple((LIQUID_COMPONENTS[l], VAPOR_COMPONENTS[j]) for (l, j) in mb_maps.shared) == ((:CO2, :CO2), (:H2O, :H2O))
    @assert Tuple(VAPOR_COMPONENTS[j] for j in mb_maps.vapor) == (:N2, :O2)
    @assert all(isconcretetype(eltype(map)) for map in values(mb_maps))
    return true
end

check_phase_indices()

const NSPECIES = length(species_index)
const NREACTIONS = size(stoich, 2)
const W_PER_MW = 1e6

# ========== Shared property calculations ==========
const LNK_A = (-3.038325, 216.049, 132.899, -0.52135, 231.465)
const LNK_B = (-7008.357, -12431.7, -13445.9, -2545.53, -12092.1)
const LNK_C = (0.0, -35.4819, -22.4773, 0.0, -36.7816)
const LNK_D = (-0.00313489, 0.0, 0.0, 0.0, 0.0)

function lnK(T, r)
    return LNK_A[r] + LNK_B[r] / T + LNK_C[r] * log(T) + LNK_D[r] * T
end

### Vapor pressure of Water [=] Pa (From Akula et al. Equation S30)
function get_Pvap(des_T)
    A = 72.55
    B = -7206.7
    C = -7.1385
    D = 4.05e-6

    return exp(A + B / des_T + C * log(des_T) + D * des_T^2)
end

### Henry's constant of des_CO2 (Simplified from Akula et al. Equation S31)
function get_H(x_MEA, x_H2O, T_L)
    w_MEA = (x_MEA * 61.08) / (x_MEA * 61.08 + x_H2O * 18.01528)
    w_H2O = 1.0 - w_MEA

    t = T_L - 273.15
    α_MW = 1.70981 + 0.03972 * t - 4.3e-4 * t^2 - 2.20377 * w_H2O

    He_CO2_H2O = 3.52e6 * exp(-2113.0 / T_L)
    base = 0.0289738 * exp(935.0 / T_L)
    N2O_ratio_term = exp(w_MEA * log(base))
    mixing_term = exp(w_MEA * w_H2O * α_MW)

    return He_CO2_H2O * N2O_ratio_term * mixing_term
end

# ========== Shared enthalpy calculations ==========
R = 8.314
const C_MEA = (2.6161, 3.706e-3, 3.787e-6, 0.0, 0.0)
const C_H2O = (4.2107, -1.696e-3, 2.568e-5, -1.095e-7, 3.038e-10)
const A_CO2 = (5.457, 1.045e-3, -1.157e5)
const A_H2O = (3.47, 1.45e-3, 1.21e4)
const A_N2 = (3.28, 5.93e-4, 4.0e3)
const A_O2 = (3.639, 5.06e-4, -2.27e4)

function get_Hvap(T)
    c = (5.66e4, 0.61204, -0.6257, 0.3988)
    Tc = 647.096
    Tr = T / Tc
    return c[1] * (1 - Tr)^(c[2] + c[3] * Tr + c[4] * Tr^2)
end

function H_H2O_liq(T)
    return MW[:H2O] * (
        C_H2O[1] * ((T - 273.15) - 25) +
        C_H2O[2] * ((T - 273.15)^2 - 25^2) / 2 +
        C_H2O[3] * ((T - 273.15)^3 - 25^3) / 3 +
        C_H2O[4] * ((T - 273.15)^4 - 25^4) / 4 +
        C_H2O[5] * ((T - 273.15)^5 - 25^5) / 5
    )
end

function H_MEA_liq(T)
    return MW[:MEA] * (
        C_MEA[1] * ((T - 273.15) - 25) +
        C_MEA[2] * ((T - 273.15)^2 - 25^2) / 2 +
        C_MEA[3] * ((T - 273.15)^3 - 25^3) / 3
    )
end

H_H2O_vap(T) = R * (A_H2O[1] * (T - 298.15) + A_H2O[2] * ((T^2 - 298.15^2) / 2) - A_H2O[3] * (1 / T - 1 / 298.15)) + get_Hvap(298.15)
H_CO2_vap(T) = R * (A_CO2[1] * (T - 298.15) + A_CO2[2] * ((T^2 - 298.15^2) / 2) - A_CO2[3] * (1 / T - 1 / 298.15))
H_N2_vap(T) = R * (A_N2[1] * (T - 298.15) + A_N2[2] * ((T^2 - 298.15^2) / 2) - A_N2[3] * (1 / T - 1 / 298.15))
H_O2_vap(T) = R * (A_O2[1] * (T - 298.15) + A_O2[2] * ((T^2 - 298.15^2) / 2) - A_O2[3] * (1 / T - 1 / 298.15))

# ========== Shared scalar expressions ==========
apparent_MEA(x_MEA, x_MEA2p, x_Carbamate) =
    x_MEA + x_MEA2p + x_Carbamate

apparent_H2O(x_H2O, x_Hp, x_OHm, x_HCO3m) =
    x_H2O + x_Hp + x_OHm + x_HCO3m

apparent_CO2(x_CO2, x_HCO3m, x_CO3_2m, x_Carbamate) =
    x_CO2 + x_HCO3m + x_CO3_2m + x_Carbamate

liquid_enthalpy(mea_amount, h2o_amount, co2_amount, T) =
    mea_amount * H_MEA_liq(T) +
    h2o_amount * H_H2O_liq(T) +
    co2_amount * (H_CO2_vap(T) - 84000.0)

vapor_enthalpy(h2o_amount, co2_amount, n2_amount, o2_amount, T) =
    h2o_amount * H_H2O_vap(T) +
    co2_amount * H_CO2_vap(T) +
    n2_amount * H_N2_vap(T) +
    o2_amount * H_O2_vap(T)

inlet_app_MEA(x, s) =
    apparent_MEA(x[LIQUID_INDEX.MEA, s], x[LIQUID_INDEX.MEA2p, s], x[LIQUID_INDEX.Carbamate, s])

inlet_app_H2O(x, s) =
    apparent_H2O(x[LIQUID_INDEX.H2O, s], x[LIQUID_INDEX.Hp, s], x[LIQUID_INDEX.OHm, s], x[LIQUID_INDEX.HCO3m, s])

inlet_app_CO2(x, s) =
    apparent_CO2(x[LIQUID_INDEX.CO2, s], x[LIQUID_INDEX.HCO3m, s], x[LIQUID_INDEX.CO3_2m, s], x[LIQUID_INDEX.Carbamate, s])

stage_app_MEA(x, s, n) =
    apparent_MEA(x[n, LIQUID_INDEX.MEA, s], x[n, LIQUID_INDEX.MEA2p, s], x[n, LIQUID_INDEX.Carbamate, s])

stage_app_H2O(x, s, n) =
    apparent_H2O(x[n, LIQUID_INDEX.H2O, s], x[n, LIQUID_INDEX.Hp, s], x[n, LIQUID_INDEX.OHm, s], x[n, LIQUID_INDEX.HCO3m, s])

stage_app_CO2(x, s, n) =
    apparent_CO2(x[n, LIQUID_INDEX.CO2, s], x[n, LIQUID_INDEX.HCO3m, s], x[n, LIQUID_INDEX.CO3_2m, s], x[n, LIQUID_INDEX.Carbamate, s])

inlet_liq_enthalpy(app_liquid, T_liquid, s) =
    liquid_enthalpy(app_liquid[1][s], app_liquid[2][s], app_liquid[3][s], T_liquid[s])

stage_liq_enthalpy(app_liquid, T_liquid, L_liquid, s, n) =
    liquid_enthalpy(
        app_liquid[1][n, s] * L_liquid[n, s],
        app_liquid[2][n, s] * L_liquid[n, s],
        app_liquid[3][n, s] * L_liquid[n, s],
        T_liquid[n, s],
    )

stage_vap_amount(y, V, s, n, j) =
    y[n, j, s] * V[n, s]

inlet_vap_enthalpy(y_amount, T_vapor, s) =
    vapor_enthalpy(
        y_amount[VAPOR_INDEX.H2O, s],
        y_amount[VAPOR_INDEX.CO2, s],
        y_amount[VAPOR_INDEX.N2, s],
        y_amount[VAPOR_INDEX.O2, s],
        T_vapor[s],
    )

stage_vap_enthalpy(y_vapor, T_vapor, V_vapor, s, n) =
    vapor_enthalpy(
        stage_vap_amount(y_vapor, V_vapor, s, n, VAPOR_INDEX.H2O),
        stage_vap_amount(y_vapor, V_vapor, s, n, VAPOR_INDEX.CO2),
        stage_vap_amount(y_vapor, V_vapor, s, n, VAPOR_INDEX.N2),
        stage_vap_amount(y_vapor, V_vapor, s, n, VAPOR_INDEX.O2),
        T_vapor[n, s],
    )

inlet_liq_enthalpy_MW(app_liquid, T_liquid, s) =
    inlet_liq_enthalpy(app_liquid, T_liquid, s) / W_PER_MW

stage_liq_enthalpy_MW(app_liquid, T_liquid, L_liquid, s, n) =
    stage_liq_enthalpy(app_liquid, T_liquid, L_liquid, s, n) / W_PER_MW

inlet_vap_enthalpy_MW(y_amount, T_vapor, s) =
    inlet_vap_enthalpy(y_amount, T_vapor, s) / W_PER_MW

stage_vap_enthalpy_MW(y_vapor, T_vapor, V_vapor, s, n) =
    stage_vap_enthalpy(y_vapor, T_vapor, V_vapor, s, n) / W_PER_MW

function helper_self_check()
    check_phase_indices()
    Ts = (298.15, 313.15, 350.0)
    for T in Ts
        @assert all(isfinite(lnK(T, r)) for r in 1:NREACTIONS)
        @assert isfinite(lnK(T, 1))
        @assert isfinite(get_Pvap(T))
        @assert isfinite(get_H(0.1, 0.9, T))
        @assert isfinite(get_Hvap(T))
        @assert isfinite(H_H2O_liq(T))
        @assert isfinite(H_MEA_liq(T))
        @assert isfinite(H_H2O_vap(T))
        @assert isfinite(H_CO2_vap(T))
        @assert isfinite(H_N2_vap(T))
        @assert isfinite(H_O2_vap(T))
    end

    x_in = reshape(Float64.(1:length(LIQUID_COMPONENTS)), length(LIQUID_COMPONENTS), 1)
    @assert inlet_app_MEA(x_in, 1) == x_in[LIQUID_INDEX.MEA, 1] + x_in[LIQUID_INDEX.MEA2p, 1] + x_in[LIQUID_INDEX.Carbamate, 1]
    @assert inlet_app_H2O(x_in, 1) == x_in[LIQUID_INDEX.H2O, 1] + x_in[LIQUID_INDEX.Hp, 1] + x_in[LIQUID_INDEX.OHm, 1] + x_in[LIQUID_INDEX.HCO3m, 1]
    @assert inlet_app_CO2(x_in, 1) == x_in[LIQUID_INDEX.CO2, 1] + x_in[LIQUID_INDEX.HCO3m, 1] + x_in[LIQUID_INDEX.CO3_2m, 1] + x_in[LIQUID_INDEX.Carbamate, 1]

    x_stage = reshape(Float64.(1:length(LIQUID_COMPONENTS)), 1, length(LIQUID_COMPONENTS), 1)
    @assert stage_app_MEA(x_stage, 1, 1) == x_stage[1, LIQUID_INDEX.MEA, 1] + x_stage[1, LIQUID_INDEX.MEA2p, 1] + x_stage[1, LIQUID_INDEX.Carbamate, 1]
    @assert stage_app_H2O(x_stage, 1, 1) == x_stage[1, LIQUID_INDEX.H2O, 1] + x_stage[1, LIQUID_INDEX.Hp, 1] + x_stage[1, LIQUID_INDEX.OHm, 1] + x_stage[1, LIQUID_INDEX.HCO3m, 1]
    @assert stage_app_CO2(x_stage, 1, 1) == x_stage[1, LIQUID_INDEX.CO2, 1] + x_stage[1, LIQUID_INDEX.HCO3m, 1] + x_stage[1, LIQUID_INDEX.CO3_2m, 1] + x_stage[1, LIQUID_INDEX.Carbamate, 1]

    y_in = reshape(Float64.(10 .+ (1:length(VAPOR_COMPONENTS))), length(VAPOR_COMPONENTS), 1)
    T_in = [313.15]
    @assert inlet_vap_enthalpy(y_in, T_in, 1) == vapor_enthalpy(y_in[VAPOR_INDEX.H2O, 1], y_in[VAPOR_INDEX.CO2, 1], y_in[VAPOR_INDEX.N2, 1], y_in[VAPOR_INDEX.O2, 1], T_in[1])

    y_stage = reshape(Float64.(20 .+ (1:length(VAPOR_COMPONENTS))), 1, length(VAPOR_COMPONENTS), 1)
    V_stage = reshape([2.0], 1, 1)
    T_stage = reshape([323.15], 1, 1)
    @assert stage_vap_enthalpy(y_stage, T_stage, V_stage, 1, 1) == vapor_enthalpy(
        y_stage[1, VAPOR_INDEX.H2O, 1] * V_stage[1, 1],
        y_stage[1, VAPOR_INDEX.CO2, 1] * V_stage[1, 1],
        y_stage[1, VAPOR_INDEX.N2, 1] * V_stage[1, 1],
        y_stage[1, VAPOR_INDEX.O2, 1] * V_stage[1, 1],
        T_stage[1, 1],
    )
    return true
end

full_inlet_vap_enthalpy(y_amount, T_vapor, s) =
    vapor_enthalpy(
        y_amount[GLOBAL_INDEX.H2O, s],
        y_amount[GLOBAL_INDEX.CO2, s],
        y_amount[GLOBAL_INDEX.N2, s],
        y_amount[GLOBAL_INDEX.O2, s],
        T_vapor[s],
    )

full_stage_vap_enthalpy(y_vapor, T_vapor, V_vapor, s, n) =
    vapor_enthalpy(
        y_vapor[n, GLOBAL_INDEX.H2O, s] * V_vapor[n, s],
        y_vapor[n, GLOBAL_INDEX.CO2, s] * V_vapor[n, s],
        y_vapor[n, GLOBAL_INDEX.N2, s] * V_vapor[n, s],
        y_vapor[n, GLOBAL_INDEX.O2, s] * V_vapor[n, s],
        T_vapor[n, s],
    )

full_inlet_vap_enthalpy_MW(y_amount, T_vapor, s) =
    full_inlet_vap_enthalpy(y_amount, T_vapor, s) / W_PER_MW

full_stage_vap_enthalpy_MW(y_vapor, T_vapor, V_vapor, s, n) =
    full_stage_vap_enthalpy(y_vapor, T_vapor, V_vapor, s, n) / W_PER_MW


#TODO check if these are used at all
const LOG_MOLE_FLOOR = exp(-50.0)

safe_log_mole_fraction(z) = log(max(Float64(z), LOG_MOLE_FLOOR))

liquid_log_start(k, z) = safe_log_mole_fraction(z)

vapor_log_start(k, z) = safe_log_mole_fraction(z)

liquid_log_lower(k) = -50.0

liquid_log_upper(k) = 0.0

vapor_log_lower(k) = -50.0

vapor_log_upper(k) = 0.0

# ========== JuMP-specific initialization helpers ==========
check_val(v) = JuMP.is_fixed(v) ? JuMP.fix_value(v) : JuMP.start_value(v)

"""Helper to initialize L, V, T arrays indexed by stage then scenario."""
function init_LVT(model, L, V, T, L0, V0, T0, S, N_stages)
    for n in 1:N_stages, s in S
        if L0 !== nothing
            JuMP.set_start_value(L[n, s], L0[s])
        end
        if V0 !== nothing
            JuMP.set_start_value(V[n, s], V0[s])
        end
        if T0 !== nothing
            JuMP.set_start_value(T[n, s], T0[s])
        end
    end
end

"""Helper to initialize mole fraction logs indexed by stage, species, then scenario."""
function init_mole_frac(model, log_x, log_y, log_x0, log_y0, S, N_stages)
    for n in 1:N_stages, c in 1:length(species_index), s in S
        if log_x0 !== nothing
            JuMP.set_start_value(log_x[n, c, s], log_x0[n, c, s])
        end
        if log_y0 !== nothing
            JuMP.set_start_value(log_y[n, c, s], log_y0[n, c, s])
        end
    end
end
