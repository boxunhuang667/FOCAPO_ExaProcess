function visualize_and_export_jacobian(built; output_dir = @__DIR__)
    m = built.model
    @assert m isa ExaModels.TwoStageExaModel

    var_scen_source = ExaModels.get_var_scen(m)
    con_scen_source = ExaModels.get_con_scen(m)
    rows_source = similar(var_scen_source, Int, m.meta.nnzj)
    cols_source = similar(var_scen_source, Int, m.meta.nnzj)
    NLPModels.jac_structure!(m, rows_source, cols_source)

    rows = Array(rows_source)
    cols = Array(cols_source)
    var_scen = Array(var_scen_source)
    con_scen = Array(con_scen_source)
    nscen = ExaModels.get_nscen(m)

    @assert length(var_scen) == m.meta.nvar
    @assert length(con_scen) == m.meta.ncon
    @assert count(==(0), var_scen) == built.variables.abs_d.length
    @assert all(>(0), con_scen)

    bad = count(zip(rows, cols)) do (r, c)
        rs = con_scen[r]
        cs = var_scen[c]
        return rs > 0 && cs > 0 && rs != cs
    end
    @assert bad == 0

    Jpat = sparse(rows, cols, ones(Int8, m.meta.nnzj), m.meta.ncon, m.meta.nvar)

    colperm = Int[]
    append!(colperm, findall(==(0), var_scen))
    for s in 1:nscen
        append!(colperm, findall(==(s), var_scen))
    end

    rowperm = Int[]
    append!(rowperm, findall(==(0), con_scen))
    for s in 1:nscen
        append!(rowperm, findall(==(s), con_scen))
    end

    @assert length(colperm) == m.meta.nvar
    @assert length(rowperm) == m.meta.ncon

    Jblock = Jpat[rowperm, colperm]

    block_plot = spy(
        Jblock;
        markersize = 1,
        markerstrokewidth = 0,
        title = "Scenario-ordered Jacobian sparsity pattern",
        xlabel = "Variables grouped by scenario tag",
        ylabel = "Constraints grouped by scenario tag",
        size = (1200, 900),
    )

    block_path = joinpath(output_dir, "jacobian_sparsity_block_angular.png")
    savefig(block_plot, block_path)

    return block_path
end
