# Helper functions for the replication pages. The leading underscore keeps Quarto from rendering this file.
using Dates, Downloads, Printf, Statistics

cell(x, digits) = string(x)
cell(x::Missing, digits) = ""
cell(x::Bool, digits) = x ? "yes" : "no"
cell(x::AbstractFloat, digits) = Printf.format(Printf.Format("%.$(digits)f"), x)
cell(x::Pair, digits) = cell(x[1], digits) * "<br><span class='paper-value'>" * cell(x[2], digits) * "</span>"

"""
    show_table("header" => column, ...; digits=3)

HTML table. An entry `package => paper` is shown as two lines, with the value of the paper in gray.
"""
function show_table(columns::Pair...; digits=3)
    row(tag, cells) = "<tr>" * join("<$tag>$c</$tag>" for c in cells) * "</tr>"
    head = row("th", first.(columns))
    body = join(row("td", [cell(c[i], digits) for c in last.(columns)]) for i in eachindex(last(columns[1])))
    return HTML("<table class='table table-sm results-table'><thead>$head</thead><tbody>$body</tbody></table>")
end

"""
    agreement(package, paper; digits=3)

One sentence about the differences between the values of the package and of the paper.
"""
function agreement(package, paper; digits=3)
    d = abs.(vec(package) .- vec(paper))
    return HTML("<p><strong>$(length(d)) values compared.</strong> The mean absolute difference is " *
                "$(cell(mean(d), digits)), the largest is $(cell(maximum(d), digits)).</p>")
end

"""
    rejection_rates(decisions, reps)

Call `decisions()`, which returns a vector of test decisions for one simulated data set, `reps`
times in parallel and return the share of rejections. Every task runs 100 replications, so the
result does not depend on the number of threads.
"""
function rejection_rates(decisions, reps)
    tasks = [Threads.@spawn sum(_ -> decisions(), 1:100) for _ in 1:(reps ÷ 100)]
    return sum(fetch.(tasks)) ./ reps
end

"""
    yahoo(index)

Daily closing prices of an index from Yahoo Finance, 1990 to 2012. The file is downloaded once and
stored in `docs/data`. The prices are licensed, so they are not part of the repository.
"""
function yahoo(index)
    file = joinpath(mkpath(joinpath(@__DIR__, "..", "data")), "$index.json")
    if !isfile(file)
        url = "https://query1.finance.yahoo.com/v8/finance/chart/%5E$index?period1=631152000&period2=1356998400&interval=1d"
        Downloads.download(url, file; headers=["User-Agent" => "Mozilla/5.0"])
    end
    json = read(file, String)
    entries(name) = split(match(Regex("\"$name\":\\[(.*?)\\]"), json)[1], ',')
    days = Date.(unix2datetime.(parse.(Int, entries("timestamp"))))
    return Dict(day => round(parse(Float64, v); digits=2)
                for (day, v) in zip(days, entries("close")) if v != "null")
end

"""
    run_r(script, tables...)

Run an R script. It reads the CSV files `commandArgs(TRUE)[1]`, `[2]`, ... with the given tables and writes a
CSV table to the standard output, which is returned as a `DataFrame`.
"""
function run_r(script, tables...)
    mktempdir() do dir
        files = [CSV.write(joinpath(dir, "table$i.csv"), t) for (i, t) in enumerate(tables)]
        code = joinpath(dir, "script.R")
        write(code, script)
        return CSV.read(IOBuffer(read(`Rscript $code $files`)), DataFrame)
    end
end
