# The documentation page "Code structure" names many files and functions. These tests fail if
# one of them is renamed or removed, or if a new source file is missing on the page.

const _CS_ROOT = pkgdir(StatsOrdinalPatterns)
const _CS_PAGE = joinpath(_CS_ROOT, "docs", "page_files", "code_structure.qmd")

# All Julia files in `dir` as paths relative to the package folder, with `/` as separator
function _cs_julia_files(dir)
  files = String[]
  for (root, _, names) in walkdir(joinpath(_CS_ROOT, dir)), name in names
    endswith(name, ".jl") || continue
    push!(files, replace(relpath(joinpath(root, name), _CS_ROOT), '\\' => '/'))
  end
  return files
end

# Does the file name `mention` on the page refer to `file`? A mention is a full path, a bare
# file name, or a name like `*_cl_functions.jl`, where `*` stands for one of the families.
function _cs_refers_to(mention, file)
  occursin('/', mention) && return mention == file
  startswith(mention, "*") || return mention == basename(file)
  return any(f -> f * mention[2:end] == basename(file), ("op", "gop", "acf", "kappa", "sop", "sacf"))
end

@testset "code structure page is up to date" begin
  page = read(_CS_PAGE, String)
  src_files = _cs_julia_files("src")
  files = [src_files; _cs_julia_files("ext"); _cs_julia_files("test"); "docs/make.jl"]

  mentions = unique(String(m[1]) for m in eachmatch(r"`([\w*/]+\.jl)`", page))
  @test length(mentions) > 40
  @test filter(m -> !any(f -> _cs_refers_to(m, f), files), mentions) == []

  # Every source file is on the page, except for the vendored code
  own_files = filter(f -> !startswith(f, "src/vendor/"), src_files)
  @test filter(f -> !any(m -> _cs_refers_to(m, f), mentions), own_files) == []

  folders = unique(String(m[1]) for m in eachmatch(r"`((?:src|docs)/[\w/]*/)`", page))
  @test filter(f -> !isdir(joinpath(_CS_ROOT, f)), folders) == []

  # Linked functions and types are exported and link to their own reference page
  links = [(String(m[1]), String(m[2])) for m in eachmatch(r"\[`(\w+)`\]\(\.\./reference/(\w+)\.qmd\)", page)]
  @test length(links) > 100
  @test filter(l -> l[1] != l[2], links) == []
  @test filter(l -> !Base.isexported(StatsOrdinalPatterns, Symbol(l[1])), links) == []

  # Internal functions that the instructions on the page refer to
  for name in (:_tail_op, :_crit_val_op, :_asymp_pval, :OrdinalChart,
    :_supports_pattern_length, :_pattern_length_text, :init_dgp_op!, :update_dgp_op!,
    :fill_mat_dgp_sop!, :init_mat!, :rl_op_oc, :ContinuousDGP, :DiscreteDGP, :SpatialDGP)
    @test occursin(string(name), page)
    @test isdefined(StatsOrdinalPatterns, name)
  end

  # The figures name files as well, some of them without the leading `src/`
  figures = [String(m[1]) for m in eachmatch(r"\((images/[\w.]+)\)", page)]
  @test length(figures) == 4
  for figure in figures
    svg = read(joinpath(dirname(_CS_PAGE), figure), String)
    names = [String(m.match) for m in eachmatch(r"[\w*/]+\.jl\b", svg)]
    @test filter(n -> !any(f -> _cs_refers_to(n, f) || f == "src/" * n, files), names) == []
  end
end
