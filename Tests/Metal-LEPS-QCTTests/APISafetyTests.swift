import Metal
import Testing
import simd

@testable import LEPSQCTCore

// Error-path coverage for the public LEPSQCTCore API: every validation guard
// and Metal setup failure must surface a typed LEPSQCTError instead of
// trapping or silently doing nothing. Physics oracles live in
// QuantizationTests; nothing here checks numerical results.

private let reducedMass = 0.504 * AtomicUnits.amuToAu  // H2-like, me

// Morse curve with the H2 parameters of the LEPS surface
private let morseDe = 457.7 * AtomicUnits.kJPerMolToHartree
private let morseAlpha = 1.942 * AtomicUnits.bohrToAngstrom  // bohr^-1
private let morseRe = 0.741 * AtomicUnits.angstromToBohr  // bohr

private func morsePotential(_ r: Double) -> Double {
    let e = exp(-morseAlpha * (r - morseRe))
    return morseDe * (e * e - 2.0 * e)
}

private let morseBounds = (
    0.3 * AtomicUnits.angstromToBohr, 10.0 * AtomicUnits.angstromToBohr
)

// read-only value shared by the tests; LEPSParameters is not Sendable
nonisolated(unsafe) private let lepsParameters = LEPSParameters(
    De: 457.7,  // kJ/mol
    alpha: 1.942,  // Angstrom^-1
    r_e: 0.741,  // Angstrom
    delta: (1.0 - 0.106) / (1.0 + 0.106)  // Sato parameter S = 0.106
)

// one valid H + H2 configuration, Angstrom and amu * Angstrom / fs
private let validPositions: [simd_float3] = [
    simd_float3(10.0, 0.0, 0.0),
    simd_float3(0.0, 0.0, 0.0),
    simd_float3(0.741, 0.0, 0.0),
]
private let validMomenta: [simd_float3] = [.zero, .zero, .zero]
private let validMasses: [Float] = [1.008, 1.008, 1.008]

private let metalAvailable = MTLCreateSystemDefaultDevice() != nil

@Suite("LEPS potential calculator", .enabled(if: metalAvailable))
struct LEPSPotentialCalculatorSafetyTests {

    @Test("empty positions return empty results")
    func emptyPositions() throws {
        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)

        #expect(try calculator.calculateEnergy([]).isEmpty)

        let (energies, forces) = try calculator.calculateEnergyAndForces([])
        #expect(energies.isEmpty)
        #expect(forces.isEmpty)
    }

    @Test("non-divisible positions count throws", arguments: [1, 2, 4, 5])
    func nonDivisiblePositions(positionsCount: Int) throws {
        let calculator = try LEPSPotentialCalculator(parameters: lepsParameters)
        let positions = [simd_float3](repeating: .zero, count: positionsCount)

        #expect(
            throws: LEPSQCTError.invalidConfigurationCount(
                positionsCount: positionsCount,
                atomCount: 3
            )
        ) {
            try calculator.calculateEnergy(positions)
        }

        #expect(
            throws: LEPSQCTError.invalidConfigurationCount(
                positionsCount: positionsCount,
                atomCount: 3
            )
        ) {
            try calculator.calculateEnergyAndForces(positions)
        }
    }
}

@Suite("Velocity Verlet integrator", .enabled(if: metalAvailable))
struct VelocityVerletIntegratorSafetyTests {

    private func makeIntegrator() throws -> VelocityVerletIntegrator {
        try VelocityVerletIntegrator(kernelName: "velocity_verlet_leps_kernel")
    }

    @Test("unknown kernel name throws")
    func invalidKernelName() {
        #expect(
            throws: LEPSQCTError.metalFunctionNotFound("no_such_kernel")
        ) {
            try VelocityVerletIntegrator(kernelName: "no_such_kernel")
        }
    }

    @Test("prepare rejects wrong mass count", arguments: [0, 2, 4])
    func wrongMassCount(count: Int) throws {
        let integrator = try makeIntegrator()
        let masses = [Float](repeating: 1.008, count: count)

        #expect(
            throws: LEPSQCTError.invalidAtomCount(expected: 3, actual: count)
        ) {
            try integrator.prepare(
                positions: validPositions,
                momenta: validMomenta,
                masses: masses
            )
        }
    }

    @Test("prepare rejects non-positive or non-finite mass", arguments: [0.0, -1.0, .nan, .infinity])
    func nonPositiveMass(mass: Float) throws {
        let integrator = try makeIntegrator()

        #expect(throws: LEPSQCTError.self) {
            try integrator.prepare(
                positions: validPositions,
                momenta: validMomenta,
                masses: [1.008, mass, 1.008]
            )
        }
    }

    @Test("prepare rejects mismatched position and momentum counts")
    func mismatchedCounts() throws {
        let integrator = try makeIntegrator()

        #expect(
            throws: LEPSQCTError.mismatchedBufferCounts(
                positionsCount: 3,
                momentaCount: 6
            )
        ) {
            try integrator.prepare(
                positions: validPositions,
                momenta: validMomenta + validMomenta,
                masses: validMasses
            )
        }
    }

    @Test("prepare rejects empty positions")
    func emptyPositions() throws {
        let integrator = try makeIntegrator()

        #expect(
            throws: LEPSQCTError.invalidConfigurationCount(
                positionsCount: 0,
                atomCount: 3
            )
        ) {
            try integrator.prepare(
                positions: [],
                momenta: [],
                masses: validMasses
            )
        }
    }

    @Test("prepare rejects non-divisible positions count")
    func nonDivisiblePositions() throws {
        let integrator = try makeIntegrator()
        let positions = [simd_float3](repeating: .zero, count: 4)

        #expect(
            throws: LEPSQCTError.invalidConfigurationCount(
                positionsCount: 4,
                atomCount: 3
            )
        ) {
            try integrator.prepare(
                positions: positions,
                momenta: positions,
                masses: validMasses
            )
        }
    }

    @Test("unprepared dispatch throws")
    func unpreparedDispatch() throws {
        let integrator = try makeIntegrator()

        #expect(throws: LEPSQCTError.notPrepared("VelocityVerletIntegrator")) {
            try integrator.dispatch(
                parameters: lepsParameters,
                timeStep: 0.01,
                totalSteps: 1
            )
        }
    }

    @Test("unprepared finalize throws")
    func unpreparedFinalize() throws {
        let integrator = try makeIntegrator()

        #expect(throws: LEPSQCTError.notPrepared("VelocityVerletIntegrator")) {
            try integrator.finalize()
        }
    }

    @Test("non-positive or non-finite timeStep throws", arguments: [0.0, -0.5, .nan, .infinity])
    func nonPositiveTimeStep(timeStep: Float) throws {
        let integrator = try makeIntegrator()
        try integrator.prepare(
            positions: validPositions,
            momenta: validMomenta,
            masses: validMasses
        )

        #expect(throws: LEPSQCTError.self) {
            try integrator.dispatch(
                parameters: lepsParameters,
                timeStep: timeStep,
                totalSteps: 1
            )
        }
    }
}

@Suite("DVR solver validation")
struct DVRSolverSafetyTests {

    private let rGrid = (0..<50).map { 0.5 + Double($0) * 0.1 }

    private func state(
        v: Int = 0,
        J: Double = 0.0,
        reducedMass: Double = reducedMass
    ) -> DiatomicState {
        DiatomicState(v: v, J: J, reducedMass: reducedMass, energy: 0.0)
    }

    @Test("rejects grids with fewer than two points", arguments: [0, 1])
    func tooFewGridPoints(count: Int) {
        let grid = Array(rGrid.prefix(count))

        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(),
                rGrid: grid,
                vGrid: grid.map(morsePotential)
            )
        }
    }

    @Test("rejects mismatched vGrid count")
    func mismatchedVGridCount() {
        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(),
                rGrid: rGrid,
                vGrid: rGrid.dropLast().map(morsePotential)
            )
        }
    }

    @Test("rejects non-uniform spacing")
    func nonUniformSpacing() {
        var grid = rGrid
        grid[25] += 0.05

        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(),
                rGrid: grid,
                vGrid: grid.map(morsePotential)
            )
        }
    }

    @Test("rejects non-positive spacing")
    func nonPositiveSpacing() {
        // descending grid gives dr < 0
        let descending = rGrid.reversed().map { $0 }
        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(),
                rGrid: descending,
                vGrid: descending.map(morsePotential)
            )
        }

        // repeated points give dr = 0
        let repeated = [Double](repeating: 1.0, count: 50)
        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(),
                rGrid: repeated,
                vGrid: repeated.map(morsePotential)
            )
        }
    }

    @Test("rejects out-of-range v", arguments: [-1, 50])
    func outOfRangeV(v: Int) {
        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(v: v),
                rGrid: rGrid,
                vGrid: rGrid.map(morsePotential)
            )
        }
    }

    @Test("rejects non-positive reducedMass", arguments: [0.0, -1.0])
    func nonPositiveReducedMass(mass: Double) {
        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(reducedMass: mass),
                rGrid: rGrid,
                vGrid: rGrid.map(morsePotential)
            )
        }
    }

    @Test("rejects negative J")
    func negativeJ() {
        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(J: -1.0),
                rGrid: rGrid,
                vGrid: rGrid.map(morsePotential)
            )
        }
    }

    @Test("rejects non-positive r when J > 0")
    func nonPositiveRWithRotation() {
        let grid = (0..<50).map { Double($0) * 0.1 }  // starts at r = 0

        #expect(throws: LEPSQCTError.self) {
            try dvrSolve(
                diatomicState: state(J: 1.0),
                rGrid: grid,
                vGrid: grid.map(morsePotential)
            )
        }
    }
}

@Suite("WKB solver validation")
struct WKBSolverSafetyTests {

    private func state(
        v: Int = 0,
        J: Double = 0.0,
        reducedMass: Double = reducedMass
    ) -> DiatomicState {
        DiatomicState(v: v, J: J, reducedMass: reducedMass, energy: 0.0)
    }

    @Test("rejects negative v")
    func negativeV() {
        #expect(throws: LEPSQCTError.self) {
            try wkbSolve(
                diatomicState: state(v: -1),
                potentialFn: morsePotential,
                rBounds: morseBounds
            )
        }
    }

    @Test("rejects negative J")
    func negativeJ() {
        #expect(throws: LEPSQCTError.self) {
            try wkbSolve(
                diatomicState: state(J: -1.0),
                potentialFn: morsePotential,
                rBounds: morseBounds
            )
        }
    }

    @Test("rejects non-positive reducedMass", arguments: [0.0, -1.0])
    func nonPositiveReducedMass(mass: Double) {
        #expect(throws: LEPSQCTError.self) {
            try wkbSolve(
                diatomicState: state(reducedMass: mass),
                potentialFn: morsePotential,
                rBounds: morseBounds
            )
        }
    }

    @Test("rejects invalid rBounds")
    func invalidRBounds() {
        let invalidBounds: [(Double, Double)] = [
            (0.0, 10.0),  // lower bound not positive
            (-1.0, 10.0),  // negative lower bound
            (10.0, 0.3),  // reversed
            (1.0, 1.0),  // degenerate
            (.nan, 10.0),  // non-finite
            (0.3, .infinity),
        ]

        for bounds in invalidBounds {
            #expect(throws: LEPSQCTError.self) {
                try wkbSolve(
                    diatomicState: state(),
                    potentialFn: morsePotential,
                    rBounds: bounds
                )
            }
        }
    }

    @Test("rejects numNodes below two", arguments: [0, 1])
    func tooFewNodes(numNodes: Int) {
        #expect(throws: LEPSQCTError.self) {
            try wkbSolve(
                diatomicState: state(),
                potentialFn: morsePotential,
                rBounds: morseBounds,
                numNodes: numNodes
            )
        }
    }

    @Test("unbound vibrational level throws wkbRootNotFound")
    func unboundV() {
        // v = 50 lies far above the H2 Morse dissociation limit, so the
        // quantization root search cannot bracket a bound state
        #expect(throws: LEPSQCTError.self) {
            try wkbSolve(
                diatomicState: state(v: 50),
                potentialFn: morsePotential,
                rBounds: morseBounds
            )
        }
    }
}

@Suite("Initial state sampler")
struct InitialStateSamplerSafetyTests {

    private let masses = [1.008, 1.008, 1.008]

    private func makePreparedSampler() throws -> InitialStateSampler {
        let sampler = InitialStateSampler()
        try sampler.prepare(
            v: 0,
            J: 0.0,
            diatomicPotential: morsePotential,
            masses: masses
        )
        return sampler
    }

    @Test("unprepared sample throws")
    func unpreparedSample() {
        #expect(throws: LEPSQCTError.notPrepared("InitialStateSampler")) {
            try InitialStateSampler().sample(
                collisionEnergy: 60.0,
                impactParameter: 0.0,
                initialSeparation: 10.0
            )
        }
    }

    @Test("prepare rejects wrong mass count", arguments: [0, 2, 4])
    func wrongMassCount(count: Int) {
        let sampler = InitialStateSampler()

        #expect(
            throws: LEPSQCTError.invalidAtomCount(expected: 3, actual: count)
        ) {
            try sampler.prepare(
                v: 0,
                J: 0.0,
                diatomicPotential: morsePotential,
                masses: [Double](repeating: 1.008, count: count)
            )
        }
    }

    @Test("prepare rejects non-positive or non-finite mass", arguments: [0.0, -1.0, .nan, .infinity])
    func nonPositiveMass(mass: Double) {
        let sampler = InitialStateSampler()

        #expect(throws: LEPSQCTError.self) {
            try sampler.prepare(
                v: 0,
                J: 0.0,
                diatomicPotential: morsePotential,
                masses: [1.008, mass, 1.008]
            )
        }
    }

    @Test("sample rejects negative collisionEnergy")
    func negativeCollisionEnergy() throws {
        let sampler = try makePreparedSampler()

        #expect(throws: LEPSQCTError.self) {
            try sampler.sample(
                collisionEnergy: -1.0,
                impactParameter: 0.0,
                initialSeparation: 10.0
            )
        }
    }

    @Test("sample rejects negative impactParameter")
    func negativeImpactParameter() throws {
        let sampler = try makePreparedSampler()

        #expect(throws: LEPSQCTError.self) {
            try sampler.sample(
                collisionEnergy: 60.0,
                impactParameter: -1.0,
                initialSeparation: 10.0
            )
        }
    }

    @Test("sample rejects non-positive initialSeparation", arguments: [0.0, -1.0])
    func nonPositiveSeparation(separation: Double) throws {
        let sampler = try makePreparedSampler()

        #expect(throws: LEPSQCTError.self) {
            try sampler.sample(
                collisionEnergy: 60.0,
                impactParameter: 0.0,
                initialSeparation: separation
            )
        }
    }
}