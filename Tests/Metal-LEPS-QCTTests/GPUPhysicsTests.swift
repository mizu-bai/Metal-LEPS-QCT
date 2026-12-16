import Metal
import Testing
import simd

@testable import LEPSQCTCore

// GPU physics regression tests: LEPS forces against central finite
// differences, conservation laws under Velocity Verlet integration,
// fragment-aware trajectory sealing, and asymptotic channel classification.
// The Metal suites are gated on device availability; the classification
// suite is pure CPU and always runs.

private let metalAvailable = MTLCreateSystemDefaultDevice() != nil

// H + H2 LEPS surface (Sato parameter S = 0.106), a read-only value shared
// by the tests
private let lepsParameters = LEPSParameters(
    De: 457.7,  // kJ/mol
    alpha: 1.942,  // Angstrom^-1
    r_e: 0.741,  // Angstrom
    delta: (1.0 - 0.106) / (1.0 + 0.106)
)

private let massesAmu = [1.008, 1.008, 1.008]
private let massesFloat: [Float] = [1.008, 1.008, 1.008]

// one full prepare -> dispatch -> finalize cycle on the GPU
private func integrate(
    positions: [simd_float3],
    momenta: [simd_float3],
    timeStep: Float,
    totalSteps: UInt32
) throws -> (positions: [simd_float3], momenta: [simd_float3]) {
    let integrator = try VelocityVerletIntegrator(
        kernelName: "velocity_verlet_leps_kernel"
    )
    try integrator.prepare(
        positions: positions,
        momenta: momenta,
        masses: massesFloat
    )
    try integrator.dispatch(
        parameters: lepsParameters,
        timeStep: timeStep,
        totalSteps: totalSteps
    )
    return try integrator.finalize()
}

// total energy in kJ/mol: GPU potential plus kinetic energy evaluated in
// Double from the float32 phase space (1 amu * Angstrom^2 / fs^2 = 1e4 kJ/mol)
private func totalEnergy(
    _ calculator: LEPSPotentialCalculator,
    positions: [simd_float3],
    momenta: [simd_float3]
) throws -> Double {
    let potential = Double(try calculator.calculateEnergy(positions)[0])

    var kinetic = 0.0

    for i in 0..<3 {
        let velocity = simd_double3(momenta[i]) / massesAmu[i]
        kinetic += 0.5 * massesAmu[i] * simd_length_squared(velocity) * 1.0e4
    }

    return kinetic + potential
}

private func totalMomentum(_ momenta: [simd_float3]) -> simd_double3 {
    momenta.reduce(simd_double3.zero) { $0 + simd_double3($1) }
}

private func totalAngularMomentum(
    positions: [simd_float3],
    momenta: [simd_float3]
) -> simd_double3 {
    var angularMomentum = simd_double3.zero

    for i in 0..<3 {
        angularMomentum += simd_cross(
            simd_double3(positions[i]),
            simd_double3(momenta[i])
        )
    }

    return angularMomentum
}

@Suite("LEPS GPU physics", .enabled(if: metalAvailable))
struct LEPSGPUPhysicsTests {

    // asymmetric 3D geometry with all three pairs interacting
    private let geometry: [simd_float3] = [
        simd_float3(1.5, 0.3, -0.4),
        simd_float3(0.0, 0.0, 0.0),
        simd_float3(0.8, 0.7, 0.2),
    ]

    @Test("analytic forces match central finite differences")
    func forcesAgainstFiniteDifferences() throws {
        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)
        let (_, forces) = try calculator.calculateEnergyAndForces(geometry)

        let h = 1.0e-3  // Angstrom

        for atom in 0..<3 {
            for component in 0..<3 {
                var plus = geometry
                var minus = geometry
                plus[atom][component] += Float(h)
                minus[atom][component] -= Float(h)

                let ePlus = Double(try calculator.calculateEnergy(plus)[0])
                let eMinus = Double(try calculator.calculateEnergy(minus)[0])
                let fdForce = -(ePlus - eMinus) / (2.0 * h)

                // float32 energy noise (~3e-5 kJ/mol at these magnitudes)
                // divided by 2h dominates the finite-difference error
                #expect(
                    abs(Double(forces[atom][component]) - fdForce) < 0.05
                )
            }
        }
    }

    @Test("diatomic limit matches the analytic Morse curve")
    func diatomicLimit() throws {
        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)

        for i in 0...25 {
            let r = 0.5 + 2.5 * Double(i) / 25.0

            let positions: [simd_float3] = [
                simd_float3(1000.0, 0.0, 0.0),
                simd_float3(0.0, 0.0, 0.0),
                simd_float3(Float(r), 0.0, 0.0),
            ]

            let energy = Double(try calculator.calculateEnergy(positions)[0])
            let morse = morsePotentialKJPerMol(r: r, parameters: lepsParameters)

            #expect(abs(energy - morse) < 0.02)
        }
    }

    @Test("net force vanishes (Newton's third law)")
    func netForce() throws {
        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)
        let (_, forces) = try calculator.calculateEnergyAndForces(geometry)

        let net = forces[0] + forces[1] + forces[2]
        #expect(simd_length(net) < 1.0e-4)
    }
}

@Suite("Velocity Verlet GPU integration", .enabled(if: metalAvailable))
struct VelocityVerletGPUPhysicsTests {

    @Test("bound H2 orbit conserves energy, momentum, and angular momentum")
    func boundOrbitConservation() throws {
        // stationary spectator A at 50 Angstrom: every dot(dr, dv) involving
        // A vanishes, so the trajectory is never sealed and integrates all
        // 500 steps; BC carries a near-circular ro-vibrational orbit
        let positions: [simd_float3] = [
            simd_float3(50.0, 0.0, 0.0),
            simd_float3(0.0, 0.0, 0.0),
            simd_float3(0.741, 0.0, 0.0),
        ]
        let momenta: [simd_float3] = [
            .zero,
            simd_float3(0.0, -0.02, 0.0),
            simd_float3(0.0, 0.02, 0.0),
        ]

        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)
        let energyInitial = try totalEnergy(
            calculator,
            positions: positions,
            momenta: momenta
        )
        let momentumInitial = totalMomentum(momenta)
        let angularInitial = totalAngularMomentum(
            positions: positions,
            momenta: momenta
        )

        let (finalPositions, finalMomenta) = try integrate(
            positions: positions,
            momenta: momenta,
            timeStep: 0.05,
            totalSteps: 500
        )

        // the orbit must actually have propagated
        #expect(finalPositions != positions)

        let energyFinal = try totalEnergy(
            calculator,
            positions: finalPositions,
            momenta: finalMomenta
        )
        let momentumFinal = totalMomentum(finalMomenta)
        let angularFinal = totalAngularMomentum(
            positions: finalPositions,
            momenta: finalMomenta
        )

        #expect(abs(energyFinal - energyInitial) < 0.1)
        #expect(simd_length(momentumFinal - momentumInitial) < 1.0e-4)
        #expect(simd_length(angularFinal - angularInitial) < 1.0e-4)
    }

    @Test("head-on collision conserves energy and momentum and ends in a bound channel")
    func headOnCollision() throws {
        // collinear A + BC approach along z, E_col = 60 kJ/mol, b = 0; the
        // total energy stays far below the three-body asymptote, so the
        // outcome must be a bound atom + diatom channel
        let collisionEnergy = 60.0  // kJ/mol
        let muCollision = massesAmu[0] * (massesAmu[1] + massesAmu[2])
            / massesAmu.reduce(0.0, +)
        let relativeVelocity = sqrt(2.0 * collisionEnergy * 1.0e-4 / muCollision)

        let positions: [simd_float3] = [
            simd_float3(0.0, 0.0, 10.0),
            simd_float3(0.0, 0.0, -0.3705),
            simd_float3(0.0, 0.0, 0.3705),
        ]
        let momenta: [simd_float3] = [
            simd_float3(0.0, 0.0, Float(-massesAmu[0] * relativeVelocity)),
            .zero,
            .zero,
        ]

        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)
        let energyInitial = try totalEnergy(
            calculator,
            positions: positions,
            momenta: momenta
        )
        let momentumInitial = totalMomentum(momenta)

        let (finalPositions, finalMomenta) = try integrate(
            positions: positions,
            momenta: momenta,
            timeStep: 0.1,
            totalSteps: 4000
        )

        let energyFinal = try totalEnergy(
            calculator,
            positions: finalPositions,
            momenta: finalMomenta
        )
        let momentumFinal = totalMomentum(finalMomenta)

        #expect(abs(energyFinal - energyInitial) < 1.0)
        #expect(simd_length(momentumFinal - momentumInitial) < 1.0e-3)

        let channel = try classifyTrajectory(
            positions: finalPositions,
            momenta: finalMomenta,
            masses: massesAmu,
            parameters: lepsParameters
        )

        #expect(
            channel == .nonReactiveBC || channel == .reactiveAB
                || channel == .reactiveAC
        )
    }
}

@Suite("Fragment-aware sealing", .enabled(if: metalAvailable))
struct FragmentSealingTests {

    // bound diatom at r_e centered on the origin, perpendicular to x so a
    // spectator on the x axis is farther than kSealedDistance from both atoms
    private func boundPair(_ i: Int, _ j: Int) -> [simd_float3] {
        var positions = [simd_float3](repeating: .zero, count: 3)
        positions[i] = simd_float3(0.0, -0.3705, 0.0)
        positions[j] = simd_float3(0.0, 0.3705, 0.0)
        return positions
    }

    @Test("incoming A + BC does not seal")
    func incomingDoesNotSeal() throws {
        var positions = boundPair(1, 2)
        positions[0] = simd_float3(10.5, 0.0, 0.0)

        let momenta: [simd_float3] = [
            simd_float3(-0.05, 0.0, 0.0),  // A moves inward
            .zero,
            .zero,
        ]

        let (finalPositions, _) = try integrate(
            positions: positions,
            momenta: momenta,
            timeStep: 0.1,
            totalSteps: 200
        )

        // the trajectory must have propagated: A moved closer to BC (the
        // force at 10.5 Angstrom is below the float32 momentum ulp, so the
        // momenta may legitimately stay bitwise unchanged)
        #expect(finalPositions != positions)
        #expect(
            simd_distance(finalPositions[0], finalPositions[1])
                < simd_distance(positions[0], positions[1])
        )
    }

    @Test(
        "receding bound atom + diatom channels seal at step 0",
        arguments: [0, 1, 2]
    )
    func recedingBoundChannelsSeal(spectator: Int) throws {
        let pair = (0..<3).filter { $0 != spectator }
        var positions = boundPair(pair[0], pair[1])
        positions[spectator] = simd_float3(11.0, 0.0, 0.0)

        var momenta = [simd_float3](repeating: .zero, count: 3)
        momenta[spectator] = simd_float3(0.05, 0.0, 0.0)  // receding

        let (finalPositions, finalMomenta) = try integrate(
            positions: positions,
            momenta: momenta,
            timeStep: 0.1,
            totalSteps: 500
        )

        // sealed before the first update: phase space bitwise unchanged
        #expect(finalPositions == positions)
        #expect(finalMomenta == momenta)
    }

    @Test("receding unbound diatom does not seal at step 0")
    func recedingUnboundDoesNotSeal() throws {
        var positions = boundPair(1, 2)
        positions[0] = simd_float3(11.0, 0.0, 0.0)

        // internal kinetic energy ~1587 kJ/mol > 2 * De = 915.4 kJ/mol, so
        // the BC pair is unbound even though it starts at r_e
        let momenta: [simd_float3] = [
            simd_float3(0.05, 0.0, 0.0),  // spectator receding
            simd_float3(0.0, -0.4, 0.0),
            simd_float3(0.0, 0.4, 0.0),
        ]

        let (finalPositions, _) = try integrate(
            positions: positions,
            momenta: momenta,
            timeStep: 0.1,
            totalSteps: 50
        )

        // not sealed at step 0: the unbound pair flew apart
        #expect(finalPositions != positions)
        #expect(
            simd_distance(finalPositions[1], finalPositions[2])
                > simd_distance(positions[1], positions[2])
        )
    }

    @Test("three-body dissociation seals at step 0")
    func threeBodyDissociationSeals() throws {
        let positions: [simd_float3] = [
            simd_float3(0.0, 0.0, 0.0),
            simd_float3(12.0, 0.0, 0.0),
            simd_float3(0.0, 12.0, 0.0),
        ]
        // every atom recedes from the centroid, so all pairs move apart
        let momenta: [simd_float3] = [
            simd_float3(-0.04, -0.04, 0.0),
            simd_float3(0.08, -0.04, 0.0),
            simd_float3(-0.04, 0.08, 0.0),
        ]

        let (finalPositions, finalMomenta) = try integrate(
            positions: positions,
            momenta: momenta,
            timeStep: 0.1,
            totalSteps: 500
        )

        #expect(finalPositions == positions)
        #expect(finalMomenta == momenta)
    }
}

@Suite("Trajectory classification")
struct TrajectoryClassificationTests {

    // bound diatom at r_e centered on the origin, perpendicular to x
    private func boundPair(_ i: Int, _ j: Int) -> [simd_float3] {
        var positions = [simd_float3](repeating: .zero, count: 3)
        positions[i] = simd_float3(0.0, -0.3705, 0.0)
        positions[j] = simd_float3(0.0, 0.3705, 0.0)
        return positions
    }

    private func classify(
        _ positions: [simd_float3],
        _ momenta: [simd_float3]
    ) throws -> ProductChannel {
        try classifyTrajectory(
            positions: positions,
            momenta: momenta,
            masses: massesAmu,
            parameters: lepsParameters
        )
    }

    @Test("receding spectator with a bound pair selects the matching channel", arguments: [0, 1, 2])
    func boundChannels(spectator: Int) throws {
        let pair = (0..<3).filter { $0 != spectator }
        var positions = boundPair(pair[0], pair[1])
        positions[spectator] = simd_float3(8.0, 0.0, 0.0)

        var momenta = [simd_float3](repeating: .zero, count: 3)
        momenta[spectator] = simd_float3(0.05, 0.0, 0.0)

        let expected: ProductChannel =
            spectator == 0 ? .nonReactiveBC : (spectator == 2 ? .reactiveAB : .reactiveAC)

        #expect(try classify(positions, momenta) == expected)
    }

    @Test("all pairs far and receding classify as dissociation")
    func dissociation() throws {
        let positions: [simd_float3] = [
            simd_float3(0.0, 0.0, 0.0),
            simd_float3(8.0, 0.0, 0.0),
            simd_float3(0.0, 8.0, 0.0),
        ]
        let momenta: [simd_float3] = [
            simd_float3(-0.04, -0.04, 0.0),
            simd_float3(0.08, -0.04, 0.0),
            simd_float3(-0.04, 0.08, 0.0),
        ]

        #expect(try classify(positions, momenta) == .dissociation)
    }

    @Test("tight three-body complex stays unresolved")
    func tightComplex() throws {
        let positions: [simd_float3] = [
            simd_float3(0.9, 0.0, 0.0),
            simd_float3(0.0, 0.0, 0.0),
            simd_float3(0.4, 0.7, 0.0),
        ]
        let momenta: [simd_float3] = [.zero, .zero, .zero]

        #expect(try classify(positions, momenta) == .unresolvedComplex)
    }

    @Test("incoming unseparated fragments stay unresolved")
    func incomingFragments() throws {
        var positions = boundPair(1, 2)
        positions[0] = simd_float3(8.0, 0.0, 0.0)

        let momenta: [simd_float3] = [
            simd_float3(-0.05, 0.0, 0.0),  // A approaches, not recedes
            .zero,
            .zero,
        ]

        #expect(try classify(positions, momenta) == .unresolvedComplex)
    }

    @Test("Morse helper reproduces the well depth")
    func morseHelper() {
        #expect(
            abs(morsePotentialKJPerMol(r: 0.741, parameters: lepsParameters)
                + 457.7) < 1.0e-3
        )
        #expect(
            abs(morsePotentialKJPerMol(r: 15.0, parameters: lepsParameters))
                < 1.0e-6
        )
    }

    @Test("rejects wrong atom counts")
    func wrongCounts() {
        let positions = boundPair(1, 2)
        let momenta: [simd_float3] = [.zero, .zero, .zero]

        #expect(throws: LEPSQCTError.invalidAtomCount(expected: 3, actual: 2)) {
            try classifyTrajectory(
                positions: Array(positions.prefix(2)),
                momenta: momenta,
                masses: massesAmu,
                parameters: lepsParameters
            )
        }

        #expect(throws: LEPSQCTError.invalidAtomCount(expected: 3, actual: 2)) {
            try classifyTrajectory(
                positions: positions,
                momenta: Array(momenta.prefix(2)),
                masses: massesAmu,
                parameters: lepsParameters
            )
        }

        #expect(throws: LEPSQCTError.invalidAtomCount(expected: 3, actual: 2)) {
            try classifyTrajectory(
                positions: positions,
                momenta: momenta,
                masses: [1.008, 1.008],
                parameters: lepsParameters
            )
        }
    }

    @Test("rejects non-positive or non-finite masses", arguments: [0.0, -1.0, .nan, .infinity])
    func invalidMasses(mass: Double) {
        #expect(throws: LEPSQCTError.self) {
            try classifyTrajectory(
                positions: boundPair(1, 2),
                momenta: [.zero, .zero, .zero],
                masses: [1.008, mass, 1.008],
                parameters: lepsParameters
            )
        }
    }

    @Test("rejects non-positive or non-finite separationCutoff", arguments: [0.0, -1.0, .nan, .infinity])
    func invalidCutoff(cutoff: Double) {
        #expect(throws: LEPSQCTError.self) {
            try classifyTrajectory(
                positions: boundPair(1, 2),
                momenta: [.zero, .zero, .zero],
                masses: massesAmu,
                parameters: lepsParameters,
                separationCutoff: cutoff
            )
        }
    }
}

@Suite("QCT observables and conservation")
struct QCTObservableTests {

    @Test("fixed impact parameter returns the exact value")
    func fixedImpactParameter() throws {
        var rng = SplitMix64(seed: 42)

        #expect(try sampleImpactParameter(.fixed(0.0), using: &rng) == 0.0)
        #expect(try sampleImpactParameter(.fixed(1.25), using: &rng) == 1.25)
    }

    @Test("disk-uniform sampling matches the collision-disk moments")
    func diskUniformMoments() throws {
        let bMax = 1.5
        var rng = SplitMix64(seed: 0xB0B_2026)
        let sampleCount = 20_000

        var sum = 0.0
        var sumSquared = 0.0

        for _ in 0..<sampleCount {
            let b = try sampleImpactParameter(
                .diskUniform(bMax: bMax),
                using: &rng
            )

            #expect(b >= 0.0)
            #expect(b <= bMax)

            sum += b
            sumSquared += b * b
        }

        let mean = sum / Double(sampleCount)
        let meanSquare = sumSquared / Double(sampleCount)

        // radial density P(b) = 2 b / bMax^2 gives <b> = 2/3 bMax and
        // <b^2> = 1/2 bMax^2; the tolerances are about four Monte Carlo
        // standard errors at N = 20000
        #expect(abs(mean - 2.0 / 3.0 * bMax) < 0.01)
        #expect(abs(meanSquare - 0.5 * bMax * bMax) < 0.02)
    }

    @Test("rejects invalid fixed impact parameters", arguments: [-1.0, .nan, .infinity])
    func invalidFixedB(b: Double) {
        var rng = SplitMix64(seed: 1)

        #expect(throws: LEPSQCTError.self) {
            try sampleImpactParameter(.fixed(b), using: &rng)
        }
    }

    @Test("rejects invalid bMax", arguments: [-1.0, .nan, .infinity])
    func invalidBMax(bMax: Double) {
        var rng = SplitMix64(seed: 1)

        #expect(throws: LEPSQCTError.self) {
            try sampleImpactParameter(.diskUniform(bMax: bMax), using: &rng)
        }
    }

    @Test("cross section follows pi bMax^2 p with the binomial standard error")
    func crossSectionFormula() throws {
        let estimate = try estimateCrossSection(
            reactiveCount: 250,
            validCount: 1000,
            bMax: 1.5
        )

        let p = 0.25
        let diskArea = Double.pi * 1.5 * 1.5

        #expect(estimate.probability == p)
        #expect(estimate.reactiveCount == 250)
        #expect(estimate.validCount == 1000)
        #expect(abs(estimate.crossSection - diskArea * p) < 1.0e-12)
        #expect(
            abs(estimate.standardError - diskArea * sqrt(p * (1.0 - p) / 1000.0))
                < 1.0e-12
        )
    }

    @Test(
        "fully reactive and non-reactive ensembles have zero standard error",
        arguments: [0, 1000]
    )
    func crossSectionEdges(reactiveCount: Int) throws {
        let estimate = try estimateCrossSection(
            reactiveCount: reactiveCount,
            validCount: 1000,
            bMax: 1.5
        )

        let diskArea = Double.pi * 1.5 * 1.5

        #expect(estimate.crossSection == (reactiveCount == 0 ? 0.0 : diskArea))
        #expect(estimate.standardError == 0.0)
    }

    @Test("zero bMax gives a vanishing cross section")
    func zeroBMax() throws {
        let estimate = try estimateCrossSection(
            reactiveCount: 5,
            validCount: 10,
            bMax: 0.0
        )

        #expect(estimate.probability == 0.5)
        #expect(estimate.crossSection == 0.0)
        #expect(estimate.standardError == 0.0)
    }

    @Test("rejects invalid cross section inputs")
    func invalidCrossSectionInputs() {
        // (reactiveCount, validCount, bMax) combinations that must throw
        let invalid: [(Int, Int, Double)] = [
            (0, 0, 1.5),  // no resolved trajectories
            (1, -5, 1.5),  // negative validCount
            (-1, 10, 1.5),  // negative reactiveCount
            (11, 10, 1.5),  // more reactive than valid
            (5, 10, -1.5),  // negative bMax
            (5, 10, .nan),
            (5, 10, .infinity),
        ]

        for (reactiveCount, validCount, bMax) in invalid {
            #expect(throws: LEPSQCTError.self) {
                try estimateCrossSection(
                    reactiveCount: reactiveCount,
                    validCount: validCount,
                    bMax: bMax
                )
            }
        }
    }

    // two bound ro-vibrational H2 orbits in one batch, each with a stationary
    // spectator far away so nothing seals before the full 500 steps
    private let orbitPositions: [simd_float3] = [
        simd_float3(50.0, 0.0, 0.0),
        simd_float3(0.0, 0.0, 0.0),
        simd_float3(0.741, 0.0, 0.0),
        simd_float3(-50.0, 0.0, 0.0),
        simd_float3(0.0, 30.0, 0.0),
        simd_float3(0.741, 30.0, 0.0),
    ]
    private let orbitMomenta: [simd_float3] = [
        .zero,
        simd_float3(0.0, -0.02, 0.0),
        simd_float3(0.0, 0.02, 0.0),
        .zero,
        simd_float3(0.02, 0.0, 0.0),
        simd_float3(-0.02, 0.0, 0.0),
    ]

    @Test(
        "batched conservation stats stay small for bound H2 orbits",
        .enabled(if: metalAvailable)
    )
    func batchedConservation() throws {
        let (finalPositions, finalMomenta) = try integrate(
            positions: orbitPositions,
            momenta: orbitMomenta,
            timeStep: 0.05,
            totalSteps: 500
        )

        // both orbits must actually have propagated
        #expect(finalPositions != orbitPositions)

        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)
        let stats = try evaluateConservationStats(
            calculator: calculator,
            initialPositions: orbitPositions,
            initialMomenta: orbitMomenta,
            finalPositions: finalPositions,
            finalMomenta: finalMomenta,
            masses: massesAmu
        )

        #expect(stats.maxEnergyDrift.isFinite)
        #expect(stats.rmsEnergyDrift.isFinite)
        #expect(stats.maxMomentumDrift.isFinite)
        #expect(stats.maxAngularMomentumDrift.isFinite)

        #expect(stats.maxEnergyDrift < 0.1)
        #expect(stats.rmsEnergyDrift <= stats.maxEnergyDrift)
        #expect(stats.maxMomentumDrift < 1.0e-4)
        #expect(stats.maxAngularMomentumDrift < 1.0e-4)
    }

    @Test("conservation stats reject invalid inputs", .enabled(if: metalAvailable))
    func conservationValidation() throws {
        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)

        let positions = Array(orbitPositions.prefix(3))
        let momenta = Array(orbitMomenta.prefix(3))

        func evaluate(
            initialPositions: [simd_float3],
            initialMomenta: [simd_float3],
            finalPositions: [simd_float3],
            finalMomenta: [simd_float3],
            masses: [Double]
        ) throws {
            _ = try evaluateConservationStats(
                calculator: calculator,
                initialPositions: initialPositions,
                initialMomenta: initialMomenta,
                finalPositions: finalPositions,
                finalMomenta: finalMomenta,
                masses: masses
            )
        }

        #expect(throws: LEPSQCTError.invalidAtomCount(expected: 3, actual: 2)) {
            try evaluate(
                initialPositions: positions,
                initialMomenta: momenta,
                finalPositions: positions,
                finalMomenta: momenta,
                masses: [1.008, 1.008]
            )
        }

        for mass in [0.0, -1.0, .nan, .infinity] {
            #expect(throws: LEPSQCTError.self) {
                try evaluate(
                    initialPositions: positions,
                    initialMomenta: momenta,
                    finalPositions: positions,
                    finalMomenta: momenta,
                    masses: [1.008, mass, 1.008]
                )
            }
        }

        #expect(
            throws: LEPSQCTError.mismatchedBufferCounts(
                positionsCount: 3,
                momentaCount: 6
            )
        ) {
            try evaluate(
                initialPositions: positions,
                initialMomenta: momenta + momenta,
                finalPositions: positions,
                finalMomenta: momenta,
                masses: massesAmu
            )
        }

        #expect(
            throws: LEPSQCTError.mismatchedBufferCounts(
                positionsCount: 3,
                momentaCount: 6
            )
        ) {
            try evaluate(
                initialPositions: positions,
                initialMomenta: momenta,
                finalPositions: positions,
                finalMomenta: momenta + momenta,
                masses: massesAmu
            )
        }

        // initial and final ensembles differ in size
        #expect(throws: LEPSQCTError.self) {
            try evaluate(
                initialPositions: positions,
                initialMomenta: momenta,
                finalPositions: orbitPositions,
                finalMomenta: orbitMomenta,
                masses: massesAmu
            )
        }

        #expect(
            throws: LEPSQCTError.invalidConfigurationCount(
                positionsCount: 0,
                atomCount: 3
            )
        ) {
            try evaluate(
                initialPositions: [],
                initialMomenta: [],
                finalPositions: [],
                finalMomenta: [],
                masses: massesAmu
            )
        }

        let four = [simd_float3](repeating: .zero, count: 4)
        #expect(
            throws: LEPSQCTError.invalidConfigurationCount(
                positionsCount: 4,
                atomCount: 3
            )
        ) {
            try evaluate(
                initialPositions: four,
                initialMomenta: four,
                finalPositions: four,
                finalMomenta: four,
                masses: massesAmu
            )
        }
    }
}