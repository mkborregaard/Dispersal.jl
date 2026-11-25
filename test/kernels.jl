using Dispersal, Test, Setfield, DynamicGrids, StaticArrays
using Dispersal: dispersalprob

struct TestFormulation <: KernelFormulation end
(f::TestFormulation)(d) = 1.0

# Dispersal in radius 2 neighborhood
hood = DispersalKernel(; formulation=TestFormulation())
@test hood == DispersalKernel(Window{1}(), SMatrix{3,3}(fill(1/9, 3, 3)), TestFormulation(), 1.0, CentroidToCentroid())

@testset "ConstructionBase/Flatten/Setfield compat" begin
    hood2 = @set hood.distancemethod = AreaToArea(10.0);
    @test hood2.distancemethod == AreaToArea(10.0)
    @test DynamicGrids.radius(hood2) == 1
    @test Dispersal.formulation(hood2) == TestFormulation()
    @test hood2.cellsize == 1.0
    @test hood2.kernel == hood.kernel
    @test all(hood2.kernel .== 1/9)
end

@testset "DistanceMethod" begin
    cellsize = 1.0
    f = identity
    x, y = 10, 10

    @test dispersalprob(f, CentroidToCentroid(), x, y, cellsize) == 10sqrt(2)

    subsampling = (1.0, 2.0, 10.0, 20.0, 50.0, 70.0, 80.0)

    proba2c = map(subsampling) do ss
        dispersalprob(f, AreaToCentroid(ss), x, y, cellsize)
    end
    @test proba2c[1] == 10sqrt(2)
    @test issorted(proba2c)
    @test proba2c[end] ≈ proba2c[end-1] atol=1e-5

    proba2a = map(subsampling) do ss
        dispersalprob(f, AreaToArea(ss), x, y, cellsize)
    end
    @test proba2a[1] == 10sqrt(2)
    @test issorted(proba2a)
    @test proba2a[end] ≈ proba2a[end-1] atol=1e-5
end

@testset "Window" begin

    init =  [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 81. 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]

    test2 = [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 9.0 9.0 9.0 0.0 0.0
             0.0 0.0 0.0 9.0 9.0 9.0 0.0 0.0
             0.0 0.0 0.0 9.0 9.0 9.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]

    test3 = [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 1.0 2.0 3.0 2.0 1.0 0.0
             0.0 0.0 2.0 4.0 6.0 4.0 2.0 0.0
             0.0 0.0 3.0 6.0 9.0 6.0 3.0 0.0
             0.0 0.0 2.0 4.0 6.0 4.0 2.0 0.0
             0.0 0.0 1.0 2.0 3.0 2.0 1.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]

    @testset "inwards" begin
        ruleset = Ruleset(InwardsDispersal(; radius=1, formulation=TestFormulation()))
        output = REPLOutput(init; tspan=1:3, store=true)
        sim!(output, ruleset)
        @test output[1] == init
        @test output[2] == test2
        @test output[3] == test3
        sim!(output, ruleset; opt=SparseOpt())
        @test output[1] == init
        @test output[2] == test2
        @test output[3] == test3
        sim!(output, ruleset; proc=ThreadedCPU(), opt=SparseOpt())
        @test output[1] == init
        @test output[2] == test2
        @test output[3] == test3
    end

    @testset "outwards" begin
        ruleset = Ruleset(OutwardsDispersal(; radius=1, formulation=TestFormulation()))
        output = REPLOutput(init; tspan=1:3, store=true)
        sim!(output, ruleset)
        @test output[1] == init
        @test output[2] == test2
        @test output[3] == test3
        sim!(output, ruleset; opt=SparseOpt())
        @test output[1] == init
        @test output[2] == test2
        @test output[3] == test3
        sim!(output, ruleset; proc=ThreadedCPU())
        @test output[1] == init
        @test output[2] == test2
        @test output[3] == test3
        sim!(output, ruleset; proc=ThreadedCPU(), opt=SparseOpt())
        @test output[1] == init
        @test output[2] == test2
        @test output[3] == test3
    end

end

@testset "Positional" begin

    init =  [0.0 0.0 0.0 0.0  0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0  0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0  0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 25.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0  0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0  0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0  0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0  0.0 0.0 0.0 0.0]

    test2 = [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0
             0.0 0.0 0.0 5.0 5.0 5.0 0.0 0.0
             0.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]

    test3 = [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0
             0.0 0.0 0.0 2.0 2.0 2.0 0.0 0.0
             0.0 0.0 1.0 2.0 5.0 2.0 1.0 0.0
             0.0 0.0 0.0 2.0 2.0 2.0 0.0 0.0
             0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]

    hood = Positional((-1, 0), (0, -1), (0, 0), (1, 0), (0, 1)) 

    @testset "inwards" begin
        rule = InwardsDispersal(; stencil=hood, formulation=TestFormulation())
        output = REPLOutput(init; tspan=1:3, store=true)
        for kw in ((), (opt=SparseOpt(),), (proc=ThreadedCPU(),), (proc=ThreadedCPU(), opt=SparseOpt()))
            sim!(output, rule; kw...)
            @test output[1] == init
            @test output[2] == test2
            @test output[3] == test3
        end
    end

    @testset "outwards" begin
        rule = OutwardsDispersal(; stencil=hood, formulation=TestFormulation())
        output = REPLOutput(init; tspan=1:3, store=true)
        for kw in ((), (opt=SparseOpt(),), (proc=ThreadedCPU(),), (proc=ThreadedCPU(), opt=SparseOpt()))
            sim!(output, rule; kw...)
            @test output[1] == init
            @test output[2] == test2
            @test output[3] == test3
        end
    end

end

@testset "kernel formulation" begin
    @testset "ExponentialKernel" begin
        hood = DispersalKernel(; formulation=ExponentialKernel(0.5))
        @test DynamicGrids.radius(hood) == 1
        @test sum(DynamicGrids.kernel(hood)) ≈ 1 atol=10e-10
    end

    @testset "GeometricKernel" begin
        hood = DispersalKernel(; formulation=GeometricKernel(0.5))
        @test DynamicGrids.radius(hood) == 1
        @test sum(DynamicGrids.kernel(hood)) ≈ 1 atol=10e-10
    end

    @testset "GaussianKernel" begin
        hood = DispersalKernel(; formulation=GaussianKernel())
        @test DynamicGrids.radius(hood) == 1
        @test sum(DynamicGrids.kernel(hood)) ≈ 1 atol=10e-10
    end

    @testset "WeibullKernel" begin
        hood = DispersalKernel(; formulation=WeibullKernel())
        @test DynamicGrids.radius(hood) == 1
        @test sum(DynamicGrids.kernel(hood)) ≈ 1 atol=10e-10
    end
end

@testset "one kernel parameter per population" begin
    # A vector of parameters gives a kernel of vectors, one entry per population,
    # each matching the kernel built from that population's parameter alone
    formulations = (
        (ExponentialKernel, (0.5, 2.0)),
        (GeometricKernel, (0.5, 2.0)),
        (GaussianKernel, (0.5, 2.0)),
        (α -> WeibullKernel(α, 2.0), (1.0, 3.0)),
        (β -> WeibullKernel(1.0, β), (2.0, 3.0)),
    )
    for (F, (a, b)) in formulations
        hood = DispersalKernel(; stencil=Window{2}(), formulation=F(SA[a, b]))
        hood_a = DispersalKernel(; stencil=Window{2}(), formulation=F(a))
        hood_b = DispersalKernel(; stencil=Window{2}(), formulation=F(b))
        k = DynamicGrids.kernel(hood)
        @test eltype(k) <: SVector{2}
        @test sum(k) ≈ SA[1.0, 1.0]
        @test map(first, k) ≈ DynamicGrids.kernel(hood_a)
        @test map(last, k) ≈ DynamicGrids.kernel(hood_b)
    end

    # Dispersing two populations together matches dispersing each one separately
    init_a = zeros(7, 7); init_a[4, 4] = 100.0
    init_b = zeros(7, 7); init_b[3, 5] = 50.0
    init = map(SVector, init_a, init_b)
    for R in (InwardsDispersal, OutwardsDispersal)
        rule = R(; stencil=DispersalKernel(; stencil=Window{1}(), formulation=ExponentialKernel(SA[0.5, 2.0])))
        rule_a = R(; stencil=DispersalKernel(; stencil=Window{1}(), formulation=ExponentialKernel(0.5)))
        rule_b = R(; stencil=DispersalKernel(; stencil=Window{1}(), formulation=ExponentialKernel(2.0)))
        output = ArrayOutput(init; tspan=1:3)
        output_a = ArrayOutput(init_a; tspan=1:3)
        output_b = ArrayOutput(init_b; tspan=1:3)
        sim!(output, Ruleset(rule))
        sim!(output_a, Ruleset(rule_a))
        sim!(output_b, Ruleset(rule_b))
        @test map(first, output[3]) ≈ output_a[3]
        @test map(last, output[3]) ≈ output_b[3]
    end
end

