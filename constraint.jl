function reaction_extent(stoich, xi, s, n, l)
    extent = sum(stoich[l, r] * xi[n, r, s] for r in 1:NREACTIONS)
    return extent
end

function liquid_mb_single(x, L, x_Li, stoich, xi, s, l)
    residual = x[1, l, s] * L[1, s] -
        x_Li[l, s] -
        reaction_extent(stoich, xi, s, 1, l)
    return residual
end

function liquid_mb_first(x, L, stoich, xi, s, l)
    residual = x[1, l, s] * L[1, s] -
        x[2, l, s] * L[2, s] -
        reaction_extent(stoich, xi, s, 1, l)
    return residual
end

function liquid_mb_last(x, L, x_Li, stoich, xi, s, l, N_abs)
    residual = x[N_abs, l, s] * L[N_abs, s] -
        x_Li[l, s] -
        reaction_extent(stoich, xi, s, N_abs, l)
    return residual
end

function liquid_mb_middle(x, L, stoich, xi, s, n, l)
    residual = x[n, l, s] * L[n, s] -
        x[n + 1, l, s] * L[n + 1, s] -
        reaction_extent(stoich, xi, s, n, l)
    return residual
end

function volatile_mb_single(x, y, L, V, y_Vi, x_Li, stoich, xi, s, l, j)
    residual = x[1, l, s] * L[1, s] +
        stage_vap_amount(y, V, s, 1, j) -
        y_Vi[j, s] -
        x_Li[l, s] -
        reaction_extent(stoich, xi, s, 1, l)
    return residual
end

function volatile_mb_first(x, y, L, V, y_Vi, stoich, xi, s, l, j)
    residual = x[1, l, s] * L[1, s] +
        stage_vap_amount(y, V, s, 1, j) -
        y_Vi[j, s] -
        x[2, l, s] * L[2, s] -
        reaction_extent(stoich, xi, s, 1, l)
    return residual
end

function volatile_mb_last(x, y, L, V, x_Li, stoich, xi, s, l, j, N_abs)
    residual = x[N_abs, l, s] * L[N_abs, s] +
        stage_vap_amount(y, V, s, N_abs, j) -
        stage_vap_amount(y, V, s, N_abs - 1, j) -
        x_Li[l, s] -
        reaction_extent(stoich, xi, s, N_abs, l)
    return residual
end

function volatile_mb_middle(x, y, L, V, stoich, xi, s, n, l, j)
    residual = x[n, l, s] * L[n, s] +
        stage_vap_amount(y, V, s, n, j) -
        stage_vap_amount(y, V, s, n - 1, j) -
        x[n + 1, l, s] * L[n + 1, s] -
        reaction_extent(stoich, xi, s, n, l)
    return residual
end

function vapor_mb(y, V, y_Vi, s, n, j)
    residual = y[n, j, s] * V[n, s] - y_Vi[j, s]
    return residual
end

function h2o_vle_log(P, log_y, log_x, P_H2O_sat, s, n)
    residual = log(P) +
        log_y[n, VAPOR_INDEX.H2O, s] -
        log_x[n, LIQUID_INDEX.H2O, s] -
        log(P_H2O_sat[n, s])
    return residual
end

function co2_vle_log(P, log_y, log_x, He_CO2, MW_avg, density, s, n)
    residual = log(P) +
        log_y[n, VAPOR_INDEX.CO2, s] -
        log(He_CO2[n, s]) -
        log_x[n, LIQUID_INDEX.CO2, s] -
        log(density) +
        log(MW_avg[n, s])
    return residual
end

function rxn_eq1(T, log_x, s, n)
    residual = lnK(T[n, s], 1) +
        log_x[n, LIQUID_INDEX.MEA2p, s] -
        log_x[n, LIQUID_INDEX.MEA, s] -
        log_x[n, LIQUID_INDEX.Hp, s]
    return residual
end

function rxn_eq2(T, log_x, s, n)
    residual = lnK(T[n, s], 2) +
        log_x[n, LIQUID_INDEX.HCO3m, s] -
        log_x[n, LIQUID_INDEX.CO3_2m, s] -
        log_x[n, LIQUID_INDEX.Hp, s]
    return residual
end

function rxn_eq3(T, log_x, s, n)
    residual = lnK(T[n, s], 3) -
        log_x[n, LIQUID_INDEX.OHm, s] -
        log_x[n, LIQUID_INDEX.Hp, s]
    return residual
end

function rxn_eq4(T, log_x, s, n)
    residual = lnK(T[n, s], 4) +
        log_x[n, LIQUID_INDEX.Carbamate, s] -
        log_x[n, LIQUID_INDEX.MEA, s] -
        log_x[n, LIQUID_INDEX.HCO3m, s]
    return residual
end

function rxn_eq5(T, log_x, s, n)
    residual = lnK(T[n, s], 5) +
        log_x[n, LIQUID_INDEX.CO2, s] -
        log_x[n, LIQUID_INDEX.HCO3m, s] -
        log_x[n, LIQUID_INDEX.Hp, s]
    return residual
end

function mole_fraction_sum(z, s, n, nC)
    residual = sum(z[n, k, s] for k in 1:nC) - 1.0
    return residual
end

function superficial_velocity_limit(V, T, d, P, u_max_G, s, n)
    residual = V[n, s] * R * T[n, s] / (P * 101325.0) -
        u_max_G * pi * d[1]^2 / 4.0
    return residual
end

function energy_balance_single(H_liq_in, H_vap_in, Q, H_liq_out, H_vap_out, s)
    residual = H_liq_in[s] + H_vap_in[s] + Q[1, s] -
        H_liq_out[1, s] - H_vap_out[1, s]
    return residual
end

function energy_balance_first(H_liq_out, H_vap_in, Q, H_vap_out, s)
    residual = H_liq_out[2, s] + H_vap_in[s] + Q[1, s] -
        H_liq_out[1, s] - H_vap_out[1, s]
    return residual
end

function energy_balance_last(H_liq_in, H_vap_out, Q, H_liq_out, s, N_abs)
    residual = H_liq_in[s] + H_vap_out[N_abs - 1, s] + Q[N_abs, s] -
        H_liq_out[N_abs, s] - H_vap_out[N_abs, s]
    return residual
end

function energy_balance_middle(H_liq_out, H_vap_out, Q, s, n)
    residual = H_liq_out[n + 1, s] + H_vap_out[n - 1, s] + Q[n, s] -
        H_liq_out[n, s] - H_vap_out[n, s]
    return residual
end
