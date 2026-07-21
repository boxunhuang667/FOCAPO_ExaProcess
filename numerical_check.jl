using ExaModels
using JuMP
using LinearAlgebra
using NLPModels
using NLPModelsJuMP
using Printf
using Random
using SparseArrays

const DEFAULT_NUMERICAL_CHECK_OPTIONS = (;
    active_tol=1e-6,
    residual_tol=1e-6,
    scaling_tol=1e-12,
    bad_scaling_ratio=1e8,
    second_order_samples=20,
    projection_residual_tol=1e-6,
    max_projection_constraints=2000,
    max_projection_variables=20000,
    random_seed=1,
)

function _merge_check_options(options)
    names = propertynames(DEFAULT_NUMERICAL_CHECK_OPTIONS)
    values = map(names) do name
        hasproperty(options, name) ? getproperty(options, name) : getproperty(DEFAULT_NUMERICAL_CHECK_OPTIONS, name)
    end
    extra_names = setdiff(propertynames(options), names)
    extra_values = map(name -> getproperty(options, name), extra_names)
    return (; zip((names..., extra_names...), (values..., extra_values...))...)
end

function _max_or_zero(values)
    return isempty(values) ? 0.0 : maximum(values)
end

function _positive_min_or_nan(values)
    positives = values[values .> 0.0]
    return isempty(positives) ? NaN : minimum(positives)
end

function _ratio_or_inf(max_value, min_value)
    if isnan(min_value)
        return Inf
    end
    return min_value == 0.0 ? Inf : max_value / min_value
end

function _bound_violation(values, lower, upper)
    lower_violation = ifelse.(isfinite.(lower), max.(lower .- values, 0.0), 0.0)
    upper_violation = ifelse.(isfinite.(upper), max.(values .- upper, 0.0), 0.0)
    return max(_max_or_zero(lower_violation), _max_or_zero(upper_violation))
end

function _constraint_violation(cons, lower, upper)
    lower_violation = ifelse.(isfinite.(lower), max.(lower .- cons, 0.0), 0.0)
    upper_violation = ifelse.(isfinite.(upper), max.(cons .- upper, 0.0), 0.0)
    return max(_max_or_zero(lower_violation), _max_or_zero(upper_violation))
end

function _norm_ranges(J::SparseMatrixCSC, scaling_tol)
    row_norm_sq = zeros(Float64, size(J, 1))
    col_norm_sq = zeros(Float64, size(J, 2))

    for col in 1:size(J, 2)
        for ptr in J.colptr[col]:(J.colptr[col + 1] - 1)
            value_sq = abs2(Float64(J.nzval[ptr]))
            row_norm_sq[J.rowval[ptr]] += value_sq
            col_norm_sq[col] += value_sq
        end
    end

    row_norms = sqrt.(row_norm_sq)
    col_norms = sqrt.(col_norm_sq)
    row_min = _positive_min_or_nan(row_norms)
    col_min = _positive_min_or_nan(col_norms)
    row_max = _max_or_zero(row_norms)
    col_max = _max_or_zero(col_norms)

    return (;
        row_min=row_min,
        row_max=row_max,
        row_ratio=_ratio_or_inf(row_max, row_min),
        row_near_zero=count(<=(scaling_tol), row_norms),
        col_min=col_min,
        col_max=col_max,
        col_ratio=_ratio_or_inf(col_max, col_min),
        col_near_zero=count(<=(scaling_tol), col_norms),
    )
end

function _dense_condition_number(J)
    singular_values = svdvals(Matrix(J))
    min_sv = _positive_min_or_nan(singular_values)
    max_sv = _max_or_zero(singular_values)
    return (condition_number=_ratio_or_inf(max_sv, min_sv), computed=true)
end

function _as_solver_vector(values, n)
    if length(values) == n
        return values
    end
    return zeros(Float64, n)
end

function _model_backend(model)
    if hasproperty(model, :ext) && model.ext !== nothing && hasproperty(model.ext, :backend)
        return model.ext.backend
    end
    return nothing
end

function _model_array(model, values)
    backend = _model_backend(model)
    return backend === nothing ? values : ExaModels.convert_array(values, backend)
end

function _cpu_vector(values)
    return Float64.(Array(values))
end

function _jacobian_matrix(model, x_eval)
    rows = _model_array(model, zeros(Int, model.meta.nnzj))
    cols = _model_array(model, zeros(Int, model.meta.nnzj))
    NLPModels.jac_structure!(model, rows, cols)
    vals = NLPModels.jac_coord(model, x_eval)
    return sparse(
        Int.(Array(rows)),
        Int.(Array(cols)),
        Float64.(Array(vals)),
        model.meta.ncon,
        model.meta.nvar,
    )
end

function _jump_nlp_model(model)
    NLPModelsJuMP._nlp_sync!(model)
    return NLPModelsJuMP.nlp_model(JuMP.backend(model))
end

function _jump_solution_vector(model, nlp, index_map)
    x = zeros(Float64, nlp.meta.nvar)
    for var in JuMP.all_variables(model)
        nlp_index = index_map[JuMP.index(var)].value
        x[nlp_index] = Float64(JuMP.value(var))
    end

    return x
end

function _jacobian_warnings(scaling, options)
    warnings = String[]
    if scaling.row_near_zero > 0
        push!(warnings, "$(scaling.row_near_zero) Jacobian rows have near-zero norm")
    end
    if scaling.col_near_zero > 0
        push!(warnings, "$(scaling.col_near_zero) Jacobian columns have near-zero norm")
    end
    if scaling.row_ratio > options.bad_scaling_ratio
        push!(warnings, "Jacobian row scaling ratio exceeds $(options.bad_scaling_ratio)")
    end
    if scaling.col_ratio > options.bad_scaling_ratio
        push!(warnings, "Jacobian column scaling ratio exceeds $(options.bad_scaling_ratio)")
    end

    return warnings
end

function _second_order_sample_check(model, x_eval, y_eval, J, active_constraints, active_lower, active_upper, options)
    nvar = model.meta.nvar
    free_variables = .!(active_lower .| active_upper)
    free_count = count(free_variables)
    active_count = count(active_constraints)

    if free_count == 0
        return (status=:inconclusive, samples=0, min_curvature=NaN,
            max_projection_residual=NaN, reason="no free variables")
    end
    if free_count > options.max_projection_variables
        return (status=:inconclusive, samples=0, min_curvature=NaN,
            max_projection_residual=NaN, reason="too many free variables for projected sampling")
    end
    if active_count > options.max_projection_constraints
        return (status=:inconclusive, samples=0, min_curvature=NaN,
            max_projection_residual=NaN, reason="too many active constraints for projected sampling")
    end

    rng = MersenneTwister(options.random_seed)
    free_index = findall(free_variables)
    active_index = findall(active_constraints)
    active_jacobian = J[active_index, free_index]
    projection_factor = nothing

    if active_count > 0
        gram = active_jacobian * transpose(active_jacobian)
        try
            projection_factor = factorize(gram)
        catch err
            return (status=:inconclusive, samples=0, min_curvature=NaN,
                max_projection_residual=NaN, reason="active constraint projection failed: $(err)")
        end
    end

    min_curvature = Inf
    max_projection_residual = 0.0
    accepted_samples = 0

    for _ in 1:options.second_order_samples
        direction_free = randn(rng, free_count)
        if active_count > 0
            rhs = active_jacobian * direction_free
            correction = try
                transpose(active_jacobian) * (projection_factor \ rhs)
            catch err
                return (status=:inconclusive, samples=accepted_samples, min_curvature=NaN,
                    max_projection_residual=max_projection_residual,
                    reason="active constraint projection solve failed: $(err)")
            end
            direction_free .-= correction
            projected_rhs = active_jacobian * direction_free
            max_projection_residual = max(max_projection_residual, norm(projected_rhs, Inf))
        end

        direction_norm = norm(direction_free)
        if direction_norm <= options.projection_residual_tol
            continue
        end

        direction = zeros(Float64, nvar)
        direction[free_index] .= direction_free ./ direction_norm
        hess_direction = try
            NLPModels.hprod(model, x_eval, y_eval, _model_array(model, direction); obj_weight=1.0)
        catch err
            return (status=:inconclusive, samples=accepted_samples, min_curvature=NaN,
                max_projection_residual=max_projection_residual,
                reason="Hessian-vector product failed: $(err)")
        end
        curvature = dot(direction, _cpu_vector(hess_direction))
        min_curvature = min(min_curvature, Float64(curvature))
        accepted_samples += 1
    end

    if accepted_samples == 0
        return (status=:inconclusive, samples=0, min_curvature=NaN,
            max_projection_residual=max_projection_residual, reason="no nonzero projected samples")
    end
    if max_projection_residual > options.projection_residual_tol
        return (status=:inconclusive, samples=accepted_samples, min_curvature=min_curvature,
            max_projection_residual=max_projection_residual, reason="projection residual exceeded tolerance")
    end

    status = min_curvature >= -options.residual_tol ? :sampled_nonnegative : :negative_sampled_curvature
    return (status=status, samples=accepted_samples, min_curvature=min_curvature,
        max_projection_residual=max_projection_residual, reason="")
end

function _print_numerical_report(report)
    println("Numerical robustness check:")
    @printf("  primal violation: %.6e\n", report.kkt.primal_violation)
    @printf("  stationarity residual: %.6e\n", report.kkt.stationarity_residual)
    @printf("  bound complementarity residual: %.6e\n", report.kkt.bound_complementarity_residual)
    @printf("  active constraints: %d / %d\n", report.active_set.active_constraints, report.active_set.total_constraints)
    @printf("  active variable bounds: lower=%d, upper=%d\n",
        report.active_set.active_lower_bounds, report.active_set.active_upper_bounds)
    @printf("  max active constraint |multiplier|: %.6e\n", report.active_set.max_active_constraint_multiplier)
    @printf("  max inactive constraint |multiplier|: %.6e\n", report.active_set.max_inactive_constraint_multiplier)
    @printf("  active superficial-velocity constraints: %d\n", report.active_set.active_superficial_velocity_constraints)
    @printf("  Jacobian row norm ratio: %.6e\n", report.scaling.row_ratio)
    @printf("  Jacobian column norm ratio: %.6e\n", report.scaling.col_ratio)

    if report.conditioning.computed
        @printf("  dense Jacobian condition number: %.6e\n", report.conditioning.condition_number)
    else
        println("  dense Jacobian condition number: skipped")
    end

    println("  second-order sampled status: ", report.second_order.status)
    @printf("  second-order min sampled curvature: %.6e\n", report.second_order.min_curvature)
    if !isempty(report.second_order.reason)
        println("  second-order note: ", report.second_order.reason)
    end

    for warning in report.warnings
        println("  warning: ", warning)
    end
end

function _print_jump_numerical_report(report)
    println("Numerical robustness check:")
    @printf("  Jacobian row norm ratio: %.6e\n", report.scaling.row_ratio)
    @printf("  Jacobian column norm ratio: %.6e\n", report.scaling.col_ratio)

    if report.conditioning.computed
        @printf("  dense Jacobian condition number: %.6e\n", report.conditioning.condition_number)
    else
        println("  dense Jacobian condition number: skipped")
    end

    for warning in report.warnings
        println("  warning: ", warning)
    end
end

function _check_jump_numerical_robustness(built, result; verbose=true, options=NamedTuple())
    options = _merge_check_options(options)
    nlp, index_map = _jump_nlp_model(built.model)
    x_eval = _jump_solution_vector(built.model, nlp, index_map)
    J = _jacobian_matrix(nlp, x_eval)
    scaling = _norm_ranges(J, options.scaling_tol)
    conditioning = _dense_condition_number(J)
    warnings = _jacobian_warnings(scaling, options)

    report = (;
        backend=result.backend,
        scaling=scaling,
        conditioning=conditioning,
        warnings=Tuple(warnings),
    )

    if verbose
        _print_jump_numerical_report(report)
    end

    return report
end

function check_numerical_robustness(built, result; verbose=true, options=NamedTuple())
    if built.model isa JuMP.AbstractModel
        return _check_jump_numerical_robustness(built, result; verbose=verbose, options=options)
    end

    options = _merge_check_options(options)
    model = built.model
    meta = model.meta
    solver = result.solver
    x = _as_solver_vector(solver.x, meta.nvar)
    y = _as_solver_vector(solver.multipliers, meta.ncon)
    zL = _as_solver_vector(solver.multipliers_L, meta.nvar)
    zU = _as_solver_vector(solver.multipliers_U, meta.nvar)
    lvar = _cpu_vector(meta.lvar)
    uvar = _cpu_vector(meta.uvar)
    lcon = _cpu_vector(meta.lcon)
    ucon = _cpu_vector(meta.ucon)
    x_eval = _model_array(model, x)
    y_eval = _model_array(model, y)

    cons = _cpu_vector(NLPModels.cons(model, x_eval))
    grad = _cpu_vector(NLPModels.grad(model, x_eval))
    J = _jacobian_matrix(model, x_eval)
    stationarity = grad + transpose(J) * y - zL + zU

    lower_bound_gap = ifelse.(isfinite.(lvar), x .- lvar, 0.0)
    upper_bound_gap = ifelse.(isfinite.(uvar), uvar .- x, 0.0)
    lower_complementarity = abs.(zL .* lower_bound_gap)
    upper_complementarity = abs.(zU .* upper_bound_gap)
    active_lower = isfinite.(lvar) .& (abs.(x .- lvar) .<= options.active_tol)
    active_upper = isfinite.(uvar) .& (abs.(x .- uvar) .<= options.active_tol)
    active_equal = isfinite.(lcon) .& isfinite.(ucon) .& (lcon .== ucon)
    active_con_lower = isfinite.(lcon) .& (abs.(cons .- lcon) .<= options.active_tol)
    active_con_upper = isfinite.(ucon) .& (abs.(cons .- ucon) .<= options.active_tol)
    active_constraints = active_equal .| active_con_lower .| active_con_upper
    inactive_constraints = .!active_constraints

    scaling = _norm_ranges(J, options.scaling_tol)
    conditioning = _dense_condition_number(J)
    second_order = _second_order_sample_check(
        model,
        x_eval,
        y_eval,
        J,
        active_constraints,
        active_lower,
        active_upper,
        options,
    )

    superficial_residual = result.diagnostics.superficial_velocity_residual
    active_superficial = count(>=(-options.active_tol), superficial_residual)

    warnings = _jacobian_warnings(scaling, options)
    if second_order.status == :negative_sampled_curvature
        push!(warnings, "sampled second-order curvature is negative")
    end

    report = (;
        kkt=(;
            primal_violation=max(
                _bound_violation(x, lvar, uvar),
                _constraint_violation(cons, lcon, ucon),
            ),
            stationarity_residual=norm(stationarity, Inf),
            bound_complementarity_residual=max(
                _max_or_zero(lower_complementarity),
                _max_or_zero(upper_complementarity),
            ),
            solver_primal_feas=solver.primal_feas,
            solver_dual_feas=solver.dual_feas,
        ),
        active_set=(;
            active_constraints=count(active_constraints),
            total_constraints=meta.ncon,
            active_lower_bounds=count(active_lower),
            active_upper_bounds=count(active_upper),
            max_active_constraint_multiplier=_max_or_zero(abs.(y[active_constraints])),
            max_inactive_constraint_multiplier=_max_or_zero(abs.(y[inactive_constraints])),
            max_active_lower_bound_multiplier=_max_or_zero(abs.(zL[active_lower])),
            max_active_upper_bound_multiplier=_max_or_zero(abs.(zU[active_upper])),
            active_superficial_velocity_constraints=active_superficial,
        ),
        scaling=scaling,
        conditioning=conditioning,
        second_order=second_order,
        warnings=Tuple(warnings),
    )

    if verbose
        _print_numerical_report(report)
    end

    return report
end
