import Foundation
import LEPSQCTCore
import simd

// LEPS parameters for H + H2 System
let S: Float = 0.106  // Sato parameter

let parameters = LEPSParameters(
    De: 457.7,  // kJ/mol
    alpha: 1.942,  // Angstrom^-1
    r_e: 0.741,  // Angstrom
    delta: (1.0 - S) / (1.0 + S)  // Sato parameter related delta value
)

// MARK: - command line

struct RunOptions {
    var trajectoryCount = 10_000
    var seed: UInt64 = 42
    var v = 0
    var J = 0.0
    var collisionEnergy = 60.0  // kJ/mol
    var fixedB: Double?  // Angstrom; mutually exclusive with bMax
    var bMax: Double?  // Angstrom
    var initialSeparation = 10.0  // Angstrom
    var timeStep: Float = 0.1  // fs
    var totalSteps: UInt32 = 10_000
}

let usage = """
    Usage: Metal-LEPS-QCT [options]

    Quasi-classical trajectories for A + BC collisions on the LEPS surface.

    Options:
      --trajectories <Int>    Number of trajectories (default: 10000)
      --seed <UInt64>         Sampling seed; identical seeds reproduce runs (default: 42)
      --v <Int>               BC vibrational level (default: 0)
      --J <Double>            BC rotational level (default: 0.0)
      --energy <Double>       Collision energy in kJ/mol (default: 60.0)
      --b <Double>            Fixed impact parameter in Angstrom (excludes --b-max)
      --b-max <Double>        Disk-uniform impact parameters up to b_max in Angstrom
                              (default: 1.5 when neither --b nor --b-max is given)
      --separation <Double>   Initial A-BC separation in Angstrom (default: 10.0)
      --dt <Float>            Integration time step in fs (default: 0.1)
      --steps <UInt32>        Maximum integration steps (default: 10000)
      -h, --help              Print this help and exit
    """

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

// Minimal zero-dependency parser: unknown flags, missing values, invalid
// numbers, and the mutually exclusive --b / --b-max pair all exit(1) with a
// clear message on stderr.
func parseOptions(_ arguments: [String]) -> RunOptions {
    var options = RunOptions()
    var index = 0

    func nextValue(_ flag: String) -> String {
        index += 1
        guard index < arguments.count else {
            fail("\(flag) requires a value")
        }
        return arguments[index]
    }

    while index < arguments.count {
        let flag = arguments[index]

        switch flag {
        case "--help", "-h":
            print(usage)
            exit(0)

        case "--trajectories":
            let text = nextValue(flag)
            guard let value = Int(text), value > 0 else {
                fail("--trajectories expects a positive integer, got '\(text)'")
            }
            options.trajectoryCount = value

        case "--seed":
            let text = nextValue(flag)
            guard let value = UInt64(text) else {
                fail("--seed expects an unsigned 64-bit integer, got '\(text)'")
            }
            options.seed = value

        case "--v":
            let text = nextValue(flag)
            guard let value = Int(text), value >= 0 else {
                fail("--v expects a non-negative integer, got '\(text)'")
            }
            options.v = value

        case "--J":
            let text = nextValue(flag)
            guard let value = Double(text), value.isFinite, value >= 0.0 else {
                fail("--J expects a finite non-negative number, got '\(text)'")
            }
            options.J = value

        case "--energy":
            let text = nextValue(flag)
            guard let value = Double(text), value.isFinite, value >= 0.0 else {
                fail("--energy expects a finite non-negative number, got '\(text)'")
            }
            options.collisionEnergy = value

        case "--b":
            let text = nextValue(flag)
            guard let value = Double(text), value.isFinite, value >= 0.0 else {
                fail("--b expects a finite non-negative number, got '\(text)'")
            }
            guard options.bMax == nil else {
                fail("--b and --b-max are mutually exclusive")
            }
            options.fixedB = value

        case "--b-max":
            let text = nextValue(flag)
            guard let value = Double(text), value.isFinite, value >= 0.0 else {
                fail("--b-max expects a finite non-negative number, got '\(text)'")
            }
            guard options.fixedB == nil else {
                fail("--b and --b-max are mutually exclusive")
            }
            options.bMax = value

        case "--separation":
            let text = nextValue(flag)
            guard let value = Double(text), value.isFinite, value > 0.0 else {
                fail("--separation expects a finite positive number, got '\(text)'")
            }
            options.initialSeparation = value

        case "--dt":
            let text = nextValue(flag)
            guard let value = Float(text), value.isFinite, value > 0.0 else {
                fail("--dt expects a finite positive number, got '\(text)'")
            }
            options.timeStep = value

        case "--steps":
            let text = nextValue(flag)
            guard let value = UInt32(text), value > 0 else {
                fail("--steps expects a positive integer, got '\(text)'")
            }
            options.totalSteps = value

        default:
            fail("unknown option '\(flag)' (see --help)")
        }

        index += 1
    }

    // disk-uniform sampling over [0, 1.5] Angstrom when neither flag is given
    if options.fixedB == nil && options.bMax == nil {
        options.bMax = 1.5
    }

    return options
}

let options = parseOptions(Array(CommandLine.arguments.dropFirst()))

let impactDistribution: ImpactParameterDistribution
if let b = options.fixedB {
    impactDistribution = .fixed(b)
} else {
    impactDistribution = .diskUniform(bMax: options.bMax ?? 1.5)
}

// LEPS calculator
let calculator = try LEPSPotentialCalculator(parameters: parameters)

// H2 potential: the exact Double diatomic limit of the LEPS surface,
// cross-checked against the GPU in GPUPhysicsTests.diatomicLimit; avoids
// a synchronous GPU dispatch per potential evaluation
let H2PotentialHartree: (Double) -> Double = { rBohr in
    morsePotentialHartree(rBohr: rBohr, parameters: parameters)
}

let massesAmu = [1.008, 1.008, 1.008]

// the GPU kernels are hardwired to 3 atoms
precondition(massesAmu.count == calculator.atomCount,
             "integrator expects \(calculator.atomCount) atoms")

let trajectoryCount = options.trajectoryCount

// cross-validation: DVR vs WKB vs the analytic Morse eigenenergy
do {
    let massB = massesAmu[1]
    let massC = massesAmu[2]
    let bcReducedMassAu = (massB * massC) / (massB + massC) * AtomicUnits.amuToAu

    let initialDiatomicState = DiatomicState(
        v: options.v,
        J: options.J,
        reducedMass: bcReducedMassAu,
        energy: 0.0
    )

    // DVR on a uniform interior grid; its centrifugal term uses J(J+1)
    let rGrid = try makeDVRGrid(
        rMin: 0.3 * AtomicUnits.angstromToBohr,
        rMax: 4.0 * AtomicUnits.angstromToBohr,
        interiorCount: 499
    )
    let vGrid = rGrid.map(H2PotentialHartree)

    let (dvrDiatomic, _) = try dvrSolve(
        diatomicState: initialDiatomicState,
        rGrid: rGrid,
        vGrid: vGrid
    )

    // WKB quantizes on the Langer-corrected (J+1/2)^2 centrifugal barrier
    let (wkbDiatomic, wkbTurningPoints) = try wkbSolve(
        diatomicState: initialDiatomicState,
        potentialFn: H2PotentialHartree,
        rBounds: (
            0.3 * AtomicUnits.angstromToBohr,
            10.0 * AtomicUnits.angstromToBohr
        )
    )

    print(
        "Vibrational quantization (v=\(options.v), J=\(options.J)):"
    )
    print(
        "  DVR (J(J+1))      E = "
            + String(format: "%.6f", dvrDiatomic.energy * AtomicUnits.HartreeToKJPerMol)
            + " kJ/mol"
    )
    print(
        "  WKB (Langer)      E = "
            + String(format: "%.6f", wkbDiatomic.energy * AtomicUnits.HartreeToKJPerMol)
            + " kJ/mol"
    )

    // the analytic bare-Morse oracle carries no centrifugal term, so it is
    // only a meaningful comparison at J = 0
    if options.J == 0.0 {
        let morseEnergy = morseEigenenergyHartree(
            v: options.v,
            reducedMassAu: bcReducedMassAu,
            parameters: parameters
        )
        print(
            "  Morse (analytic)  E = "
                + String(format: "%.6f", morseEnergy * AtomicUnits.HartreeToKJPerMol)
                + " kJ/mol"
        )
    }

    print(
        "  WKB turning points: r_in = "
            + String(format: "%.6f", wkbTurningPoints.rIn * AtomicUnits.bohrToAngstrom)
            + " Angstrom, r_out = "
            + String(format: "%.6f", wkbTurningPoints.rOut * AtomicUnits.bohrToAngstrom)
            + " Angstrom"
    )
    print()
}

nonisolated(unsafe) let sampler = InitialStateSampler()

try sampler.prepare(
    v: options.v,
    J: options.J,
    diatomicPotential: H2PotentialHartree,
    masses: massesAmu
)

nonisolated(unsafe) var initialPositionsBatch = [simd_float3](
    repeating: simd_float3(repeating: 0.0),
    count: trajectoryCount * 3
)
nonisolated(unsafe) var initialMomentaBatch = [simd_float3](
    repeating: simd_float3(repeating: 0.0),
    count: trajectoryCount * 3
)

initialPositionsBatch.withUnsafeMutableBufferPointer { posBuf in
    initialMomentaBatch.withUnsafeMutableBufferPointer { momBuf in
        // immutable copies of the buffer pointers so the concurrently
        // executing closure captures them without inout exclusivity issues;
        // each iteration writes a disjoint 3-element slice
        nonisolated(unsafe) let posPtr = posBuf
        nonisolated(unsafe) let momPtr = momBuf

        DispatchQueue.concurrentPerform(
            iterations: trajectoryCount,
            execute: { t in
                autoreleasepool {
                    // per-trajectory stream derived only from (seed, t), so
                    // the ensemble is identical regardless of thread scheduling
                    var seeder = SplitMix64(seed: options.seed ^ UInt64(t))
                    var rng = SplitMix64(seed: seeder.next())

                    // every input was validated by the CLI parser and
                    // prepare(), so sampling cannot throw here
                    let b = try! sampleImpactParameter(
                        impactDistribution,
                        using: &rng
                    )
                    let (initialPositions, initialMomenta) = try! sampler.sample(
                        collisionEnergy: options.collisionEnergy,
                        impactParameter: b,
                        initialSeparation: options.initialSeparation,
                        using: &rng
                    )

                    let offset = t * 3

                    posPtr[offset + 0] = initialPositions[0]
                    posPtr[offset + 1] = initialPositions[1]
                    posPtr[offset + 2] = initialPositions[2]

                    momPtr[offset + 0] = initialMomenta[0]
                    momPtr[offset + 1] = initialMomenta[1]
                    momPtr[offset + 2] = initialMomenta[2]
                }
            }
        )
    }
}

// propagation
let integrator = try VelocityVerletIntegrator(
    kernelName: "velocity_verlet_leps_kernel"
)

// prepare GPU buffers once; prepare copies the arrays and finalize returns
// fresh ones, so the initial batches stay intact for the conservation check
let massesFloat = massesAmu.map { Float($0) }
try integrator.prepare(
    positions: initialPositionsBatch,
    momenta: initialMomentaBatch,
    masses: massesFloat
)

// single dispatch so Kahan compensation spans the whole trajectory; the
// kernel breaks out early once a trajectory is sealed
try integrator.dispatch(
    parameters: parameters,
    timeStep: options.timeStep,
    totalSteps: options.totalSteps
)

let (finalPositionsBatch, finalMomentaBatch) = try integrator.finalize()

// analyze
var nonReactiveCount = 0  // A + BC -> A + BC
var reactiveABCount = 0  // A + BC -> AB + C
var reactiveACCount = 0  // A + BC -> AC + B
var dissociationCount = 0  // A + BC -> A + B + C
var unresolvedCount = 0  // still interacting or not yet separated

for t in 0..<trajectoryCount {
    let offset = t * 3

    let channel = try classifyTrajectory(
        positions: Array(finalPositionsBatch[offset..<(offset + 3)]),
        momenta: Array(finalMomentaBatch[offset..<(offset + 3)]),
        masses: massesAmu,
        parameters: parameters
    )

    switch channel {
    case .nonReactiveBC:
        nonReactiveCount += 1
    case .reactiveAB:
        reactiveABCount += 1
    case .reactiveAC:
        reactiveACCount += 1
    case .dissociation:
        dissociationCount += 1
    case .unresolvedComplex:
        unresolvedCount += 1
    }
}

let conservation = try evaluateConservationStats(
    calculator: calculator,
    initialPositions: initialPositionsBatch,
    initialMomenta: initialMomentaBatch,
    finalPositions: finalPositionsBatch,
    finalMomenta: finalMomentaBatch,
    masses: massesAmu
)

// summary
print("Run parameters:")
print("  Trajectories: \(trajectoryCount)")
print("  Seed: \(options.seed)")
print("  v = \(options.v), J = \(options.J)")
print("  Collision energy: \(options.collisionEnergy) kJ/mol")
switch impactDistribution {
case .fixed(let b):
    print("  Impact parameter: fixed b = \(b) Angstrom")
case .diskUniform(let bMax):
    print("  Impact parameter: disk-uniform, b_max = \(bMax) Angstrom")
}
print("  Time step: \(options.timeStep) fs")
print("  Max steps: \(options.totalSteps)")
print()
print("A + BC -> A + BC      : \(nonReactiveCount)")
print("A + BC -> AB + C      : \(reactiveABCount)")
print("A + BC -> AC + B      : \(reactiveACCount)")
print("A + BC -> A + B + C   : \(dissociationCount)")
print("Unresolved / Complex  : \(unresolvedCount)")
print()

let totalReactive = reactiveABCount + reactiveACCount
let validCount = trajectoryCount - unresolvedCount

if validCount > 0 {
    let reactionProbability = Double(totalReactive) / Double(validCount)

    print(
        "Reaction Probability: "
            + String(format: "%.4f", reactionProbability * 100.0)
            + " % (\(totalReactive)/\(validCount) resolved trajectories)"
    )

    if unresolvedCount > 0 {
        print(
            "  Note: \(unresolvedCount) unresolved trajectories are excluded"
                + " from the probability denominator"
        )
    }

    // the integral cross section is only defined for disk-uniform sampling
    if case .diskUniform(let bMax) = impactDistribution {
        let estimate = try estimateCrossSection(
            reactiveCount: totalReactive,
            validCount: validCount,
            bMax: bMax
        )
        print(
            "Cross Section sigma(E) = "
                + String(format: "%.4f", estimate.crossSection)
                + " +/- " + String(format: "%.4f", estimate.standardError)
                + " Angstrom^2"
        )
    }
} else {
    print("Reaction Probability: n/a (no resolved trajectories)")
}

print()
print("Conservation diagnostics:")
print(
    "  Max |dE| = " + String(format: "%.6f", conservation.maxEnergyDrift)
        + " kJ/mol"
)
print(
    "  RMS dE   = " + String(format: "%.6f", conservation.rmsEnergyDrift)
        + " kJ/mol"
)
print(
    "  Max |dP| = " + String(format: "%.3e", conservation.maxMomentumDrift)
        + " amu * Angstrom / fs"
)
print(
    "  Max |dL| = " + String(format: "%.3e", conservation.maxAngularMomentumDrift)
        + " amu * Angstrom^2 / fs"
)