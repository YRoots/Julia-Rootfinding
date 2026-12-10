

"""
Bound the rounding in a set of Chebyshev coefficients on [-1,1]^n, as `convertedApproxError` does when
it converts an approximation to the solve's type. Polynomial input is bounded by
`polynomialInputError` instead, which also covers the conversion from the power basis and a box wider
than [-1,1]^n.

Each coefficient is off by at most `macheps` times its own size, so the polynomial is off by at
most `macheps` times the sum of their sizes anywhere on [-1,1]^n. A fixed `macheps` instead is only
right when the coefficients are of order 1: from 1e-16 down it exceeds every coefficient, and the
solver overflowed the stack.

The identically zero polynomial keeps the fixed `macheps`. Its relative error is 0, which makes the
solver report no roots for a polynomial that vanishes everywhere.
"""
function polynomialRoundingError(coeff, macheps)
    absSum = sum(abs, coeff)
    return absSum > 0 ? macheps*absSum : macheps
end

"""
The coefficients of `coeff` divided by the power of two that puts the largest in [0.5, 1).

Dividing by a power of two is exact, so the polynomial keeps its roots and every coefficient keeps
its digits. It brings coefficients of any size to order 1, where a bound of macheps times their size
can neither swamp them nor underflow to 0, and where converting them to Float32 cannot overflow. The
zero polynomial is returned unchanged, as floats.
"""
function normalizedCoefficients(coeff)
    c = float.(coeff)
    largest = maximum(abs, c)
    (iszero(largest) || !isfinite(largest)) && return c
    # ldexp scales by 2^-e directly, which stays exact for subnormal coefficients, where forming
    # 2.0^-e first would overflow. exponent gives e - 1 for a mantissa in [1, 2).
    return ldexp.(c, -(exponent(largest) + 1))
end

"""
The axes of MultiPower coefficients put in the order of the solver's layout, in which axis k is
variable `ndims - k + 1`. `multipower_to_cheb` ends with this same permutation.
"""
powerToSolverAxes(coeff) = ndims(coeff) < 2 ? coeff : permutedims(coeff, vcat([2, 1], 3:ndims(coeff)))

"""
How large each basis term of a coefficient tensor of size `sz`, in the solver's layout, gets on the
box `[a, b]`.

On [-1,1] every Chebyshev polynomial and every power of x is at most 1 in absolute value. Outside it
they grow: for |x| <= R with R >= 1, |T_k(x)| <= T_k(R) = cosh(k acosh R) and |x^k| <= R^k. R is taken
per dimension as max(1, |a_i|, |b_i|). The result is 1 everywhere when the box lies in [-1,1]^n, and
Inf where the growth overflows.
"""
function basisGrowth(sz, a, b, chebyshev)
    n = length(sz)
    R = max.(1.0, abs.(Float64.(a)), abs.(Float64.(b)))
    # Axis k is variable n - k + 1.
    factors = [(r = R[n - k + 1]; ks = 0:sz[k]-1; chebyshev ? cosh.(ks .* acosh(r)) : r .^ ks) for k in 1:n]
    return [prod(factors[k][I[k]] for k in 1:n) for I in CartesianIndices(Tuple(sz))]
end

"""
    polynomialInputError(coeff, a, b, power; macheps=eps(Float64))

Bound the error of a polynomial given as coefficients, anywhere on the box `[a, b]`, as a Float64.

The polynomial is exact, so its error is rounding: in the coefficients themselves and, for the power
basis, in their conversion to the Chebyshev basis. Both are measured from the coefficients the user
gave, since the conversion's own result can be far smaller than its rounding: in Chebyshev form T_20
is one coefficient of 1, in power form its coefficients sum to 2.3e7.

- Chebyshev coefficient c_k is off by at most macheps*|c_k|, which on the box moves the polynomial by
  at most macheps*|c_k|*|T_k(R)|.
- Converting the power term c_k x^k rounds about |k| times (|k| the total degree), each time by macheps
  relative to positive partial sums of the term. Those sums, weighted by T_j(R), add up to R^k, so the
  term contributes at most about macheps*(1 + |k|)*|c_k|*R^k on the box.

`coeff` is in the solver's layout (for MultiPower, see `powerToSolverAxes`), ideally normalized by
`normalizedCoefficients`. `power` says whether it is in the power basis. The identically zero
polynomial gets `macheps`: a relative error of exactly 0 made solve report no roots for a polynomial
that vanishes everywhere. The bound is Inf when the growth on the box overflows.
"""
function polynomialInputError(coeff, a, b, power; macheps=eps(Float64))
    macheps = Float64(macheps)
    any(!iszero, coeff) || return macheps
    growth = basisGrowth(size(coeff), a, b, !power)
    error = 0.0
    for I in CartesianIndices(coeff)
        c = coeff[I]
        iszero(c) && continue
        weight = power ? 1 + sum(Tuple(I)) - ndims(coeff) : 1
        error += weight * abs(Float64(c)) * growth[I]
    end
    error *= macheps
    return error > 0 ? error : macheps
end

"""
    polynomialInput(f, a, b, T)

The Chebyshev coefficients of the MultiPower or MultiCheb `f` in the type `T`, in the solver's layout
on [-1,1]^n, and their error bound anywhere on the box `[a, b]`, in `T`.

The coefficients are normalized (see `normalizedCoefficients`) before they are converted to `T`, so
the basis conversion is done in the solve's precision on coefficients of order 1. The error is
`polynomialInputError` with `eps(T)`, rounded up so that converting it to `T` cannot shrink it.
"""
function polynomialInput(f, a, b, ::Type{T}) where {T}
    coeff = T.(normalizedCoefficients(f.coeff))
    power = f isa MultiPower
    cheb = power ? multipower_to_cheb(coeff) : coeff
    err = polynomialInputError(power ? powerToSolverAxes(coeff) : coeff, a, b, power; macheps=eps(T))
    errT = T(err)
    return cheb, (isfinite(errT) && errT < err) ? nextfloat(errT) : errT
end

"""
    warnDuplicateRoots(dupSets)

Warn once about every set of roots that could not be told apart from each other.

`dupSets` holds one vector of roots per bounding box that reports more than one root, in the original
coordinates. Nothing is printed when it is empty.
"""
function warnDuplicateRoots(dupSets)
    isempty(dupSets) && return
    formatRoot(root) = "(" * join((@sprintf("%.16g", x) for x in root), ", ") * ")"
    lines = ["  Set $i: " * join((formatRoot(root) for root in roots), ", ") for (i, roots) in enumerate(dupSets)]
    @warn "The roots in each of the following sets might be duplicates of each other:\n" *
          join(lines, "\n") *
          "\nWe suggest you check the rank of the Jacobian at these points."
end

"""
    warnUnresolvedBoxes(boxes, minBoundingIntervalSize)

Warn once about every box the solver returned without narrowing it to `minBoundingIntervalSize`.

The solver stops on a box when the error of the approximations is as large as the functions
themselves there, so it cannot tell where in the box the roots are. The roots it reports in such a
box are estimates: there may be more of them, merged into one, or the reported one may be off by up
to the box's width. Each box is a 2 x dim array in the coordinates of the search interval. Nothing is
printed when `boxes` is empty.
"""
function warnUnresolvedBoxes(boxes, minBoundingIntervalSize)
    isempty(boxes) && return
    fmt(x) = @sprintf("%.6g", Float64(x))
    formatBox(box) = join(["[" * fmt(box[1, d]) * ", " * fmt(box[2, d]) * "]" for d in 1:size(box, 2)], " x ")
    lines = ["  Box $i: " * formatBox(box) for (i, box) in enumerate(boxes)]
    @warn "Could not narrow the roots in the following boxes down to minBoundingIntervalSize " *
          "($(fmt(minBoundingIntervalSize))):\n" * join(lines, "\n") *
          "\nThe error of the functions is as large as the functions themselves there, so roots " *
          "in these boxes may be missing, merged or inaccurate. A smaller search interval, a " *
          "higher precision numtype or, for polynomial input, a better conditioned form of the " *
          "polynomial can help."
end

"""
Warn that a `Double64` solve of a callable is no more accurate than a `Float64` one, and slower.

A callable is approximated by FFTW's discrete cosine transform, which has no `Double64` method, so
the approximation is made in `Float64` and only converted to `Double64`. Its error is `Float64`'s, and
so is that of the roots, while every step after it runs in double-double arithmetic: on the larger
Chebfun2 systems a `Double64` solve of the callables took 2 to 3 times as long as a `Float64` one. Polynomial
input given as coefficients ([`MultiPower`](@ref) / [`MultiCheb`](@ref)) is exact, and is where
`Double64` gains accuracy.
"""
function warnDouble64Callable()
    @warn "numtype=Double64 with a callable: callables are approximated with FFTW, which works in " *
          "Float64, so the roots are only accurate to Float64 precision, and the solve is slower than " *
          "with numtype=Float64. Give the functions as MultiPower or MultiCheb coefficients for " *
          "Double64 accuracy, or use numtype=Float64."
end

"""
Check the arguments of [`solve`](@ref) and put the bounds in the form it works with, so bad input fails
up front with an `ArgumentError` naming the problem instead of deep inside the solver, or not at all.

Returns `(funcs, a, b)`, with `a` and `b` as new floating-point vectors of length `length(funcs)`; a
single number for a bound is used in every dimension. The arguments themselves are left unchanged.
"""
function validateSolveInput(funcs, a, b)
    (funcs isa AbstractVector || funcs isa Tuple) ||
        throw(ArgumentError("funcs must be a vector of functions, one per dimension; got a $(typeof(funcs))"))
    dim = length(funcs)
    dim > 0 || throw(ArgumentError("funcs is empty; give at least one function"))
    bound(v, name) = if v isa Real
        fill(float(v), dim)
    elseif v isa AbstractVector{<:Real}
        length(v) == dim || throw(ArgumentError(
            "$name has $(length(v)) entries but there are $dim functions; give one bound per dimension"))
        float.(collect(v))
    else
        throw(ArgumentError("$name must be a number or a vector of numbers; got a $(typeof(v))"))
    end
    a = bound(a, "a")
    b = bound(b, "b")
    all(isfinite, a) && all(isfinite, b) ||
        throw(ArgumentError("the bounds must be finite; got a = $a, b = $b"))
    for i in 1:dim
        a[i] < b[i] || throw(ArgumentError(
            "the lower bound must be below the upper bound in every dimension; in dimension $i, a = $(a[i]) and b = $(b[i])"))
    end
    for (i, f) in enumerate(funcs)
        if f isa MultiPower || f isa MultiCheb
            f.dim == dim || throw(ArgumentError(
                "function $i is a polynomial in $(f.dim) variable(s), but the system has $dim functions"))
        elseif !applicable(f, a...)
            throw(ArgumentError(f isa Function ?
                "function $i cannot be called with $dim arguments, one per dimension" :
                "function $i is a $(typeof(f)), which is not callable; give a function, MultiPower or MultiCheb"))
        end
    end
    return funcs, a, b
end

"""The number types `solve` runs in: its `numtype` must be one of these."""
const SOLVE_TYPES = (Float32, Float64, Double64)

"""
`numtype`, checked to be one of [`SOLVE_TYPES`](@ref); an `ArgumentError` otherwise.

The type used to be chosen from a `roundoff` in bits, which only ever selected one of a few types, so
the type is now named directly. Float16 was removed: its range ends at 65504 and its epsilon is 1e-3,
which the solver's scaling overflowed and its tolerances needed special cases for, and its roots were only
good to about 1e-4. BigFloat was replaced by Double64 (DoubleFloats.jl), which carries 106 bits as an
unevaluated sum of two Float64s, so its arithmetic is a handful of Float64 operations rather than calls
into MPFR: on polynomial input it was 13 to 24 times faster than a 128-bit BigFloat solve, with roots
within 1e-20 to 1e-32 of a 256-bit solve.
"""
function checkSolveType(numtype)
    numtype in SOLVE_TYPES ||
        throw(ArgumentError("numtype must be Float32, Float64 or Double64; got $numtype"))
    return numtype
end

"""
    defaultMinBoundingIntervalSize(T, polynomialInput)

The `minBoundingIntervalSize` a solve in floating-point type `T` uses when none is given, for a
system whose functions are all polynomials given as coefficients (`polynomialInput`, see
`allPolynomial`) or that has at least one callable.

The rule is the cube root of the machine epsilon of the precision the input is known to. Polynomial
coefficients are exact, so that is `T`'s. A callable is approximated in `Float64` whatever `T`, so for
a type finer than `Float64` it is `Float64`'s; a system mixing the two is held to its callables.

| `T`        | polynomial input                     | a callable  |
|:-----------|:-------------------------------------|:------------|
| `Float32`  | `eps(Float32)^(1/3)`, about `4.9e-3`  | the same    |
| `Float64`  | `1e-5`                               | `1e-5`      |
| `Double64` | `eps(Double64)^(1/3)`, about `3.7e-11`| `1e-5`      |

`Float64` keeps the long-standing `1e-5`, close to its `eps^(1/3)` of `6.1e-6`.

Going below the rule does harm rather than good. Every box larger than the value is solved again,
and a box around a root the precision cannot place more closely only breaks up when solved again:
on the Chebfun2 systems with poorly conditioned simple roots (1.2, 3.1, 3.2, 4.2, 7.2) and on pairs
of simple roots under `1e-9` apart, `Float64` polynomial input at `1e-6` to `1e-8` returned
spurious roots -- 31 for 13 on 1.2. A callable solved again on a tiny box is approximated again
there, which ran out of memory: in `Float64` at `1e-8` and in `Double64` at `1e-10` and below. In
`Double64` polynomial input every value from `1e-5` to `1e-14` gave the same roots, its boxes
coming out far smaller than any of them, so its default follows the rule.

`Float32` uses the rule for a callable too, though its boxes come out about `1e-5` wide and solving
them again would approximate the callable afresh in `Float64` on each, to near `Float64` accuracy:
at `1e-5` a well conditioned root came back to `1e-15` rather than `1e-7`, at 10 to 20 times the
cost, and roots under `1e-6` apart came back with spurious copies. That accuracy is what
`minBoundingIntervalSize=1e-5` buys a `Float32` solve of a callable, and the default does not
assume it is wanted.
"""
defaultMinBoundingIntervalSize(::Type{Float32}, polynomialInput::Bool) = eps(Float32)^(1/3)
defaultMinBoundingIntervalSize(::Type{Float64}, polynomialInput::Bool) = 1e-5
defaultMinBoundingIntervalSize(::Type{Double64}, polynomialInput::Bool) =
    polynomialInput ? Float64(eps(Double64)^(1/3)) : 1e-5

"""
    solve(funcs, a, b; verbose=false, returnBoundingBoxes=false, exact=false,
          minBoundingIntervalSize=nothing, numtype=Float64)

Find the roots of a system of functions on the search interval `[a, b]`.

Generates a Chebyshev approximation for each function on the given interval, then uses
properties of those approximations to shrink the search interval. When the information in
the approximation is insufficient to shrink it further, the interval is subdivided and the
search recurses until it zeros in on each root. One point -- and optionally a bounding box
-- is returned per root found.

# Arguments
- `funcs`: Vector of functions to solve simultaneously. Each element is either a callable
  taking one argument per dimension, or a [`MultiCheb`](@ref) / [`MultiPower`](@ref)
  polynomial.
- `a`: Vector holding the lower bound of the search interval in each dimension, in
  dimension order, or a single number to use in every dimension.
- `b`: The upper bound, likewise. It must be above `a` in every dimension, and both must
  be finite; `solve` throws an `ArgumentError` otherwise, and when a function cannot be
  called with one argument per dimension or a polynomial's dimension is not the number of
  functions.

# Keyword arguments
- `verbose::Bool = false`: Print progress of the approximation and rootfinding to the
  terminal. Useful for systems that take a long time to solve.
- `returnBoundingBoxes::Bool = false`: Also return a bounding box for each root.
- `exact::Bool = false`: Run the transformations on the approximation in higher precision,
  minimising error at some cost in speed.
- `minBoundingIntervalSize::Real`: If a root is found whose bounding interval is
  larger than this in every dimension, the system is solved again on the smaller interval.
  Smaller values give more accurate roots but increase solve time, and can cause trouble
  if the functions cannot be evaluated accurately at points close together. The value is
  absolute while the interval in question lies within `[-1, 1]`, and relative otherwise:
  for an interval with an endpoint of magnitude greater than 1, it is multiplied by that
  magnitude in that dimension. Defaults to a value for `numtype` and the input: `1e-5` for
  `Float64`, `eps(Float32)^(1/3)` (about `4.9e-3`) for `Float32`, and for `Double64`
  `eps(Double64)^(1/3)` (about `3.7e-11`) when every function is a polynomial and `1e-5` when
  any is a callable, which is approximated in `Float64`. See
  `YRoots.defaultMinBoundingIntervalSize`. A `Float32` solve of a callable given `1e-5` is
  approximated afresh around each root, to near `Float64` accuracy, at 10 to 20 times the cost.

  !!! warning
      If this is too large, the bounding boxes may be too wide to separate nearby roots, so some
      roots may be missed or reported together. If it is too small, the solver may take a very
      long time, hang or run out of memory. This happens when the error in a root's location is
      bigger than `minBoundingIntervalSize`, so the solver can never shrink the box enough to stop:
      at `1e-14`, even a well conditioned `Float64` system ran out of memory. Ill-conditioned
      systems have larger errors, so they run into this at wider values. Keep it well above the
      accuracy the roots can actually be found to.
- `numtype::Type = Float64`: The number type to solve in: `Float32`, `Float64` or `Double64`
  (106 bits, from DoubleFloats.jl; YRoots exports it). Any other type throws an
  `ArgumentError`. Every type runs the same solver. A callable is always approximated in
  `Float64`, so `Double64` can only improve the accuracy of polynomial input
  ([`MultiPower`](@ref) / [`MultiCheb`](@ref)).

# Returns
A vector of roots, each a point in the search interval. With `returnBoundingBoxes = true`,
returns `(roots, boundingBoxes)` instead, where each box is a `2 x dim` array whose first
row holds the lower bound in each dimension and whose second row holds the upper bound.

# Warnings
`solve` logs at most one of each of these warnings per call:
- The sets of roots that might be duplicates of each other: points in one bounding box that the
  solver could not tell apart, as at a multiple root. It suggests checking the rank of the
  Jacobian there.
- The boxes the solver could not narrow down to `minBoundingIntervalSize`, because the error of
  the functions is as large as the functions there. Roots in those boxes may be missing, merged
  or inaccurate. For polynomial input that error is the rounding of its coefficients in `numtype`
  on the search interval, which outside `[-1, 1]` grows with the degree; this is where a lower
  precision `numtype` runs out first. A box on which a function overflows `numtype` is reported
  here too, with its center as the root.

# Examples
```julia
julia> using YRoots

julia> solve([(x, y) -> x + y - 0.3, (x, y) -> x - y - 0.1], [-1.0, -1.0], [1.0, 1.0])
1-element Vector{Any}:
 [0.2, 0.09999999999999994]

julia> M1 = MultiPower([0 3 0 2; 1.5 0 7 0; 0 0 4 -2; 0 0 0 1]);

julia> M2 = MultiCheb([0.02 0.31; -0.43 0.19; 0.06 0]);

julia> solve([M1, M2], [-5.0, -5.0], [5.0, 5.0]);
```

!!! note "First solve of a given dimension"
    The solver is specialised on the dimension of the system. Dimensions 1 through 5 are
    precompiled when the package is installed, so their first solve returns promptly; a
    higher dimension pays a one-off compilation cost of several seconds on its first call.

!!! warning "Requirements on the input"
    `solve` is only guaranteed to work well when every function is continuous and smooth
    on the search interval and every root in it is simple. A function that is not smooth,
    or an interval containing infinitely many roots, may drive the solver into deep
    subdivision; it will give up at `maxLevel` and report a wide bounding box.
"""
function solve(funcs,a,b; verbose = false, returnBoundingBoxes = false, exact=false, minBoundingIntervalSize=nothing, numtype=Float64)
    funcs, a, b = validateSolveInput(funcs, a, b)
    # Every precision runs the same solver, generic over its number type. It solves sub-boxes by
    # calling itself, so the input above is checked once.
    T = checkSolveType(numtype)
    polynomialInput = allPolynomial(funcs)
    T === Double64 && !polynomialInput && warnDouble64Callable()
    minBoundingIntervalSize = something(minBoundingIntervalSize, defaultMinBoundingIntervalSize(T, polynomialInput))
    # The solves it makes add here, so this call warns about all of them once, their sets of possible
    # duplicate roots
    # and the boxes they could not narrow down to minBoundingIntervalSize.
    dupSets, unresolvedBoxes = Any[], Any[]
    result = solveSystem(funcs, a, b; verbose=verbose, returnBoundingBoxes=returnBoundingBoxes, exact=exact,
                         minBoundingIntervalSize=minBoundingIntervalSize, numtype=T, dupSets=dupSets,
                         unresolvedBoxes=unresolvedBoxes)
    warnDuplicateRoots(dupSets)
    warnUnresolvedBoxes(unresolvedBoxes, minBoundingIntervalSize)
    return result
end

"""
The point where a search interval `[a, b]` that could not be shrunk is split, `frac` of the way from
`a` to `b` in each dimension; `frac` is just off one half, so a root on the exact midpoint does not land
on the split. Computed from the width, so it stays inside the interval wherever the interval is: scaling
`a + b` instead gave a point outside it for an interval away from the origin: -101.96 for `[-100, -99]`.
"""
subdivisionPoint(a, b, frac) = a .+ (b .- a) .* frac

"""
Whether `[a, b]` is the box [-1, 1]^n that a polynomial's coefficients are written on. On any other box,
including the sub-boxes a solve recurses on, MultiPower and MultiCheb coefficients are first carried
onto it by the linear change of variables x = (b - a)/2 * t + (b + a)/2, as the Python solver does.
"""
isUnitBox(a, b) = all(a .== -1) && all(b .== 1)

"""
Whether every function is a polynomial given as coefficients.

A polynomial is carried onto a smaller box by transforming its coefficients, and the error of the
transformed coefficients stays that of the original ones however small the box, while a callable is
approximated afresh on it, with an error that shrinks with the function's size there.
"""
allPolynomial(funcs) = all(f isa MultiPower || f isa MultiCheb for f in funcs)

"""
Whether the Chebyshev polynomial `coeffs`, with error bound `err`, is swamped by its error on its region:
whether the error is at least the most the polynomial can vary there (the sum of its non-constant
coefficients), so that it cannot be told apart from a constant anywhere on the region.

Carried onto a smaller region, a polynomial varies less while its error bound stays the same, so a
swamped polynomial stays swamped on every part of the region, and cutting the region up cannot locate
its roots. This is what happens to polynomial input in Float32 near its zero curves.
"""
swampedByError(coeffs, err) = err >= sum(abs, coeffs) - abs(coeffs[1])

"""
What `solveSystem` returns for a search interval `[a, b]` it cannot resolve at all: the interval as one
bounding box, with its center as the root, after adding the box to `unresolvedBoxes` for `solve` to
warn about.
"""
function unresolvedResult(a, b, returnBoundingBoxes, unresolvedBoxes)
    box = permutedims(hcat(a, b))
    push!(unresolvedBoxes, box)
    root = (a .+ b) ./ 2
    return returnBoundingBoxes ? (Any[root], Any[box]) : Any[root]
end

"""
The roots and boxes one final box of the subdivision solve contributes, in the original coordinates,
as an entry `(roots, boxes, isDupSet)`.

The box is repeated once per root, so the roots and boxes a solve returns stay paired even when the
final step keeps several possible duplicates in one box. `isDupSet` says whether the box reports more
than one root, which could not be told apart.
"""
function finalBoxEntry(box, a, b)
    transformedBox = transformPoints(box.finalInterval', a, b)'
    boxRoots = Any[]
    if length(box.possibleDuplicateRoots) > 0
        for dup in box.possibleDuplicateRoots
            push!(boxRoots, transformPoints(dup, a, b))
        end
    else
        push!(boxRoots, transformPoints(getFinalPoint(box), a, b))
    end
    return (boxRoots, Any[transformedBox for _ in boxRoots], length(boxRoots) > 1)
end

"""
The error bound for a Float64 approximation `coeffs` (whose own error is `approxError`) once it is
converted to the solve's type T.

The solver allows only for rounding in T. In Float64 that already covers the approximation, so the bound
is unchanged. Below Float64 the conversion to T rounds each coefficient again; above it the Float64
rounding of the approximation is larger than anything the solver allows for. Either way the coarser of
the two is added to the bound, rounded up so converting the bound to T cannot shrink it. Without it,
Float32 returned no roots for a pair 1e-6 apart and an 80-bit solve (then in BigFloat) for one 1e-9 apart.
"""
function convertedApproxError(::Type{T}, coeffs, approxError) where {T}
    T === Float64 && return approxError
    bound = approxError + polynomialRoundingError(coeffs, max(eps(Float64), Float64(eps(T))))
    return nextfloat(T(bound))
end

"""
    solveSystem(funcs, a, b; verbose, returnBoundingBoxes, exact, minBoundingIntervalSize,
                numtype=Float64, dupSets=Any[], unresolvedBoxes=Any[])

The solver behind [`solve`](@ref), in the number type `numtype`, on input `solve` has already checked.
It solves sub-boxes by calling itself, so that check is not repeated on each of them. See `solve` for
the arguments. Each set of roots a bounding box could not separate is added to `dupSets`, in the
original coordinates, and each box it could not narrow down to `minBoundingIntervalSize` to
`unresolvedBoxes`, for `solve` to warn about once.
"""
function solveSystem(funcs,a,b; verbose, returnBoundingBoxes, exact, minBoundingIntervalSize,
                    numtype::Type{<:AbstractFloat}=Float64, dupSets=Any[], unresolvedBoxes=Any[])
    T = numtype
    dim = length(funcs)
    polys = Vector{Array{T,dim}}(undef, dim)
    errs = zeros(T, dim)
    # Get an approximation for each function.
    if verbose
        print("Approximation shapes:")
        print(" ")
    end

    unitBox = isUnitBox(a, b)
    for i in 1:dim
        if funcs[i] isa MultiPower || funcs[i] isa MultiCheb
            # The coefficients are converted to T first, so the basis conversion and the change of
            # variables onto the box are both done in the solve's precision. The error is bounded on the
            # whole box [a, b] from the coefficients the user gave (see polynomialInputError).
            polys[i], errs[i] = polynomialInput(funcs[i], a, b, T)
            if !unitBox
                # errs[i] already grows with the box. The rounding transformCheb adds for the transform
                # itself does not yet: it is measured from the coefficients before the transform, which
                # grow by up to T_n(R) on a box wider than [-1,1], so there it is understated: see the
                # TODO in getTransformationError.
                polys[i], errs[i] = transformCheb(polys[i], T.((b .- a) ./ 2), T.((b .+ a) ./ 2), errs[i], exact)
            end
        else
            # Always approximated in Float64 (FFTW's DCT has no other type), then converted.
            approx, approxError = chebApproximate(funcs[i], Float64.(a), Float64.(b))
            polys[i] = T.(approx)
            errs[i] = convertedApproxError(T, approx, approxError)
        end
        if verbose
            print(i)
            print(": ")
            print(reverse(size(polys[i])))
            if i != dim
                print(" ")
            else
                print("\n")
            end
        end
    end

    # A function too large to hold in T on this box -- T_31 on [-10, 10] overflows Float32 -- has
    # infinite coefficients or error, with which the solver finds nothing and the roots were dropped
    # without a word. Return the box as one that could not be resolved, as for a swamped polynomial below.
    if any(!all(isfinite, polys[i]) || !isfinite(errs[i]) for i in 1:dim)
        return unresolvedResult(a, b, returnBoundingBoxes, unresolvedBoxes)
    end

    if verbose
        print("Searching on interval ")
        println([[a[i],b[i]] for i in 1:dim])
    end

    #Solve the Chebyshev polynomial system
    yroots, boundingBoxes = solveChebyshevSubdivision(polys,errs;verbose=verbose,returnBoundingBoxes=true,exact=exact,
                constant_check=true, low_dim_quadratic_check=true, all_dim_quadratic_check=false)

    #If the bounding box is the entire interval, subdivide it!
    usingSubdivision = all(b-a .> minBoundingIntervalSize)
    if length(boundingBoxes) == 1 && all(finalDimSize(boundingBoxes[1]) .== 2) && usingSubdivision
        # A polynomial swamped by its error stays swamped on every part of the interval (see
        # swampedByError), so subdividing would only tile it down to minBoundingIntervalSize and return
        # every tile as a root: in Float32, 3,830 roots for 4 on one system and a run that never ended on
        # another. Return the interval as one box instead.
        if allPolynomial(funcs) && any(swampedByError(polys[i], errs[i]) for i in 1:dim)
            return unresolvedResult(a, b, returnBoundingBoxes, unresolvedBoxes)
        end
        #Subdivide the interval and resolve to get better resolution across different parts of the interval
        yroots, boundingBoxes = [], []
        for val in Iterators.product(Iterators.repeated(([false,true]), length(a))...)
            #Split almost in half
            #TODO: Do we need to combine bounding boxes in this step of the recursion as well?
            #      For now it seems safe enough to assume we won't have any roots on the midpoints.
            val = reverse(val)
            midPoint = subdivisionPoint(a, b, 0.51234912839471234)
            newA = ifelse.(val,midPoint,a)
            newB = ifelse.(val,b,midPoint)
            #Solve recursively
            if verbose
                print("Re-solving on: ")
                print(newA)
                print(" ")
                println(newB)
            end
            roots, boxes = solveSystem(funcs, newA, newB; verbose=verbose, returnBoundingBoxes=true, exact=exact, minBoundingIntervalSize = minBoundingIntervalSize,
                                      numtype=T, dupSets=dupSets, unresolvedBoxes=unresolvedBoxes)
            if length(roots) != 0
                append!(boundingBoxes,boxes)
                append!(yroots,roots)
            end
        end
        if returnBoundingBoxes
            return yroots, boundingBoxes
        else
            return yroots
        end
    end

    #TODO: Handle if we have extra roots at the top level.
    
    #If any of the bounding boxes is too large, re-solve that box.
    # Each entry is (roots, boxes, isDupSet); see finalBoxEntry.
    entries = []
    for box in boundingBoxes
        #Get the relative max size in each dimension. If a or b > 1 in magnitude, minBoundingIntervalSize is a relative number.
        #If they are < 1 in magnitude, it is an absolute number.
        newBox = transformPoints(box.finalInterval',a,b)
        newA, newB = newBox[:,1],newBox[:,2]

        # A box only a few rounding steps of T wide cannot be shrunk by solving it again: solving such a box
        # again can find nothing and drop its root. The floor of 8 steps is below every type's default, so it
        # only matters for a minBoundingIntervalSize given smaller than that.
        relMaxSize = max(minBoundingIntervalSize, 8*eps(T)) .* maximum(hcat(abs.(a),abs.(b),fill(1,length(a))),dims=2)
        if all(newB - newA .> relMaxSize)
            #Re-solve this box
            if verbose
                print("Re-solving on: ")
                print(newA)
                print(" ")
                println(newB)
            end
            roots, boxes = solveSystem(funcs, newA, newB; verbose=verbose, returnBoundingBoxes=true, exact=exact, minBoundingIntervalSize = minBoundingIntervalSize,
                                      numtype=T, dupSets=dupSets, unresolvedBoxes=unresolvedBoxes)
            if length(roots) > 0
                push!(entries, (collect(roots), collect(boxes), false))
            end
        else
            entry = finalBoxEntry(box, a, b)
            # Not re-solved, yet wider than minBoundingIntervalSize in some dimension: the solver
            # stopped here because it could not tell where in the box the roots are. A box with
            # several roots is already reported as a set of possible duplicates.
            if length(entry[1]) == 1 && any(newB - newA .> relMaxSize)
                push!(unresolvedBoxes, entry[2][1])
            end
            push!(entries, entry)
        end
    end

    # A box that could not separate its roots reports more than one.
    append!(dupSets, [entry[1] for entry in entries if entry[3]])
    finalRoots = Any[r for entry in entries for r in entry[1]]
    finalBoxes = Any[bx for entry in entries for bx in entry[2]]
    # Find and return the roots (and, optionally, the bounding boxes)
    if returnBoundingBoxes
        return finalRoots, finalBoxes
    else
        return finalRoots
    end
end
