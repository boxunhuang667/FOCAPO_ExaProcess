function reaction_extent(stoich, xi, s, n, k)
    extent = sum(stoich[k, r] * xi[n, r, s] for r in 1:NREACTIONS)
    return extent
end

function cons_reactive_mb_single(x, y, L, V, y_Vi, x_Li, stoich, xi, s, k)
    residual = x[1, k, s] * L[1, s] +
        y[1, k, s] * V[1, s] -
        y_Vi[s, k] -
        x_Li[s, k] -
        reaction_extent(stoich, xi, s, 1, k)
    return residual
end

function cons_reactive_mb_first(x, y, L, V, y_Vi, stoich, xi, s, k)
    residual = x[1, k, s] * L[1, s] +
        y[1, k, s] * V[1, s] -
        y_Vi[s, k] -
        x[2, k, s] * L[2, s] -
        reaction_extent(stoich, xi, s, 1, k)
    return residual
end

function cons_reactive_mb_last(x, y, L, V, x_Li, stoich, xi, s, k, N_abs)
    residual = x[N_abs, k, s] * L[N_abs, s] +
        y[N_abs, k, s] * V[N_abs, s] -
        y[N_abs - 1, k, s] * V[N_abs - 1, s] -
        x_Li[s, k] -
        reaction_extent(stoich, xi, s, N_abs, k)
    return residual
end

function cons_reactive_mb_middle(x, y, L, V, stoich, xi, s, n, k)
    residual = x[n, k, s] * L[n, s] +
        y[n, k, s] * V[n, s] -
        y[n - 1, k, s] * V[n - 1, s] -
        x[n + 1, k, s] * L[n + 1, s] -
        reaction_extent(stoich, xi, s, n, k)
    return residual
end

function cons_inert_mb(y, V, y_Vi, s, n, k)
    residual = y[n, k, s] * V[n, s] - y_Vi[s, k]
    return residual
end

function cons_rxne1(T, log_x, s, n)
    residual = lnK(T[n, s], 1) +
        log_x[n, MEA2p, s] -
        log_x[n, MEA, s] -
        log_x[n, Hp, s]
    return residual
end

function cons_rxne2(T, log_x, s, n)
    residual = lnK(T[n, s], 2) +
        log_x[n, HCO3m, s] -
        log_x[n, CO3_2m, s] -
        log_x[n, Hp, s]
    return residual
end

function cons_rxne3(T, log_x, s, n)
    residual = lnK(T[n, s], 3) -
        log_x[n, OHm, s] -
        log_x[n, Hp, s]
    return residual
end

function cons_rxne4(T, log_x, s, n)
    residual = lnK(T[n, s], 4) +
        log_x[n, Carbamate, s] -
        log_x[n, MEA, s] -
        log_x[n, HCO3m, s]
    return residual
end

function cons_rxne5(T, log_x, s, n)
    residual = lnK(T[n, s], 5) +
        log_x[n, CO2, s] -
        log_x[n, HCO3m, s] -
        log_x[n, Hp, s]
    return residual
end

function cons_h2o_vle(P, y, x, P_H2O_sat, s, n)
    residual = P * y[n, H2O, s] - x[n, H2O, s] * P_H2O_sat[n, s]
    return residual
end

function cons_co2_vle(P, y, x, He_CO2, MW_avg, density, s, n)
    residual = P * y[n, CO2, s] - He_CO2[n, s] * x[n, CO2, s] * density / MW_avg[n, s]
    return residual
end

function mole_fraction_sum(z, s, n, nC)
    residual = sum(z[n, k, s] for k in 1:nC) - 1.0
    return residual
end

function cons_superficial_velocity_limit(V, T, d, P, u_max_G, s, n)
    residual = V[n, s] * R * T[n, s] / (P * 101325.0) -
        u_max_G * pi * d[1]^2 / 4.0
    return residual
end

function cons_energy_single(H_liq_in, H_vap_in, Q, H_liq_out, H_vap_out, s)
    residual = H_liq_in[s] + H_vap_in[s] + Q[s, 1] -
        H_liq_out[1, s] - H_vap_out[1, s]
    return residual
end

function cons_energy_first(H_liq_out, H_vap_in, Q, H_vap_out, s)
    residual = H_liq_out[2, s] + H_vap_in[s] + Q[s, 1] -
        H_liq_out[1, s] - H_vap_out[1, s]
    return residual
end

function cons_energy_last(H_liq_in, H_vap_out, Q, H_liq_out, s, N_abs)
    residual = H_liq_in[s] + H_vap_out[N_abs - 1, s] + Q[s, N_abs] -
        H_liq_out[N_abs, s] - H_vap_out[N_abs, s]
    return residual
end

function cons_energy_middle(H_liq_out, H_vap_out, Q, s, n)
    residual = H_liq_out[n + 1, s] + H_vap_out[n - 1, s] + Q[s, n] -
        H_liq_out[n, s] - H_vap_out[n, s]
    return residual
end
