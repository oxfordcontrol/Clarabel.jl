using Test, LinearAlgebra, Clarabel, Random

@testset "coneops_PowerCone" begin

    @testset "test_coneops_powcone_gradient_primal" begin

        # the gradients of a barrier and its conjugate are inverse maps, up 
        # to sign, so the dual gradient at z = -g(s) should be -s

        rng = Random.MersenneTwister(242713)

        for α in 0.05:0.05:0.95, r in (1e-12, 1e-8, 1e-3, rand(rng), 1-1e-3, 1-1e-8), sgn in (-1,1)

            K = Clarabel.PowerCone(α)
            s1 = exp(2*randn(rng))
            s2 = exp(2*randn(rng))
            s = [s1, s2, sgn*r*s1^α*s2^(1-α)]

            g = Clarabel.gradient_primal(K,s)
            Clarabel.update_dual_grad_H(K,-g)

            @test all(isapprox.(K.grad, -s, rtol = 1e-6))
        end
    end
end
nothing
