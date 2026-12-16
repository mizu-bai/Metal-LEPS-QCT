import Foundation
import LEPSQCTCore
import simd

// LEPS parameters for H + H2 System
let S: Float = 0.106  // Sato parameter

var parameters = LEPSParameters(
    De: 457.7,  // kJ/mol
    alpha: 1.942,  // Angstrom^-1
    r_e: 0.741,  // Angstrom
    delta: (1.0 - S) / (1.0 + S)  // Sato parameter related delta value
)

// LEPS calculator
let calculator = try LEPSPotentialCalculator(parameters: parameters)

// H2 potential from LEPS
let H2PotentialHartree: (Double) -> Double = { rBohr in
    let rAngstrom = Float(rBohr * AtomicUnits.bohrToAngstrom)

    let positions: [simd_float3] = [
        simd_float3(1000.0, 0.0, 0.0),
        simd_float3(0.0, 0.0, 0.0),
        simd_float3(rAngstrom, 0.0, 0.0),
    ]

    let energies = try! calculator.calculateEnergy(positions)

    return Double(energies[0]) * AtomicUnits.kJPerMolToHartree
}

// initial state sampling
let vibrationalLevel = 0  // v
let rotationalLevel = 0.0  // J

let collisionEnergy = 60.0  // kJ/mol
let impactParameter = 0.0  // Angstrom
let initialSeparation = 10.0  // Angstrom

let massesAmu = [1.008, 1.008, 1.008]

// the GPU kernels are hardwired to 3 atoms
precondition(massesAmu.count == calculator.atomCount,
             "integrator expects \(calculator.atomCount) atoms")

let trajectoryCount = 1_000_000

// cross-validation: DVR vs WKB vs the analytic Morse eigenenergy
do {
    let massB = massesAmu[1]
    let massC = massesAmu[2]
    let bcReducedMassAu = (massB * massC) / (massB + massC) * AtomicUnits.amuToAu

    let initialDiatomicState = DiatomicState(
        v: vibrationalLevel,
        J: rotationalLevel,
        reducedMass: bcReducedMassAu,
        energy: 0.0
    )

    // DVR on the grid the sampler used before
    let rMinBohr = 0.3 * AtomicUnits.angstromToBohr
    let rMaxBohr = 4.0 * AtomicUnits.angstromToBohr
    let pointCount = 500
    let gridCount = pointCount - 1
    let dr = (rMaxBohr - rMinBohr) / Double(pointCount)

    var rGrid = [Double](repeating: 0.0, count: gridCount)
    var vGrid = [Double](repeating: 0.0, count: gridCount)

    for i in 0..<gridCount {
        rGrid[i] = (rMinBohr + dr) + Double(i) * dr
        vGrid[i] = H2PotentialHartree(rGrid[i])
    }

    let (dvrDiatomic, _) = try dvrSolve(
        diatomicState: initialDiatomicState,
        rGrid: rGrid,
        vGrid: vGrid
    )

    let (wkbDiatomic, wkbTurningPoints) = try wkbSolve(
        diatomicState: initialDiatomicState,
        potentialFn: H2PotentialHartree,
        rBounds: (
            0.3 * AtomicUnits.angstromToBohr,
            10.0 * AtomicUnits.angstromToBohr
        )
    )

    // exact Morse bound spectrum: E_v = -(alpha^2 / 2mu) * (lambda - v - 1/2)^2
    let alphaBohr = Double(parameters.alpha) * AtomicUnits.bohrToAngstrom
    let deHartree = Double(parameters.De) * AtomicUnits.kJPerMolToHartree
    let lambda = sqrt(2.0 * bcReducedMassAu * deHartree) / alphaBohr
    let morseEnergy =
        -(alphaBohr * alphaBohr / (2.0 * bcReducedMassAu))
        * pow(lambda - Double(vibrationalLevel) - 0.5, 2.0)

    print(
        "Vibrational quantization (v=\(vibrationalLevel), J=\(rotationalLevel)):"
    )
    print(
        "  DVR   E = \(dvrDiatomic.energy * AtomicUnits.HartreeToKJPerMol) kJ/mol"
    )
    print(
        "  WKB   E = \(wkbDiatomic.energy * AtomicUnits.HartreeToKJPerMol) kJ/mol"
    )
    print(
        "  Morse E = \(morseEnergy * AtomicUnits.HartreeToKJPerMol) kJ/mol (analytic)"
    )
    print(
        "  WKB turning points: r_in = \(wkbTurningPoints.rIn * AtomicUnits.bohrToAngstrom)"
            + " Angstrom, r_out = \(wkbTurningPoints.rOut * AtomicUnits.bohrToAngstrom)"
            + " Angstrom"
    )
    print()
}

nonisolated(unsafe) let sampler = InitialStateSampler()

try sampler.prepare(
    v: vibrationalLevel,
    J: rotationalLevel,
    diatomicPotential: H2PotentialHartree,
    masses: massesAmu
)

nonisolated(unsafe) var positionsBatch = [simd_float3](
    repeating: simd_float3(repeating: 0.0),
    count: trajectoryCount * 3
)
nonisolated(unsafe) var momentaBatch = [simd_float3](
    repeating: simd_float3(repeating: 0.0),
    count: trajectoryCount * 3
)

positionsBatch.withUnsafeMutableBufferPointer { posBuf in
    momentaBatch.withUnsafeMutableBufferPointer { momBuf in
        // immutable copies of the buffer pointers so the concurrently
        // executing closure captures them without inout exclusivity issues;
        // each iteration writes a disjoint 3-element slice
        nonisolated(unsafe) let posPtr = posBuf
        nonisolated(unsafe) let momPtr = momBuf

        DispatchQueue.concurrentPerform(
            iterations: trajectoryCount,
            execute: { t in
                autoreleasepool {
                    let (initialPositions, initialMomenta) = try! sampler.sample(
                        collisionEnergy: collisionEnergy,
                        impactParameter: impactParameter,
                        initialSeparation: initialSeparation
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

let timeStep: Float = 0.1  // fs
let totalSteps: UInt32 = 10_000

// prepare GPU buffers once
let massesFloat = massesAmu.map { Float($0) }
try integrator.prepare(
    positions: positionsBatch,
    momenta: momentaBatch,
    masses: massesFloat
)

// single dispatch so Kahan compensation spans the whole trajectory; the
// kernel breaks out early once a trajectory is sealed
try integrator.dispatch(
    parameters: parameters,
    timeStep: timeStep,
    totalSteps: totalSteps
)

(positionsBatch, momentaBatch) = try integrator.finalize()

// analyze
var nonReactiveCount = 0  // A + BC -> A + BC
var reactiveABCount = 0  // A + BC -> AB + C
var reactiveACCount = 0  // A + BC -> AC + B
var dissociationCount = 0  // A + BC -> A + B + C
var unresolvedCount = 0  // still interacting or not yet separated

for t in 0..<trajectoryCount {
    let offset = t * 3

    let channel = try classifyTrajectory(
        positions: Array(positionsBatch[offset..<(offset + 3)]),
        momenta: Array(momentaBatch[offset..<(offset + 3)]),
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

let totalReactive = reactiveABCount + reactiveACCount
let reactionProbability = Double(totalReactive) / Double(trajectoryCount)

// summary
print("Trajectory Count: \(trajectoryCount)")
print("Collision Energy: \(collisionEnergy) kJ/mol")
print("Impact Parameter: \(impactParameter) Angstrom")
print()
print("A + BC -> A + BC      : \(nonReactiveCount)")
print("A + BC -> AB + C      : \(reactiveABCount)")
print("A + BC -> AC + B      : \(reactiveACCount)")
print("A + BC -> A + B + C   : \(dissociationCount)")
print("Unresolved / Complex  : \(unresolvedCount)")
print()
print("Reaction Probability: \(reactionProbability * 100.0) %")
