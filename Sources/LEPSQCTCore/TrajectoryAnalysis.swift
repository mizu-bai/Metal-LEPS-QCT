import Foundation
import simd

// Asymptotic product channel of an A + BC trajectory.
public enum ProductChannel: Equatable, Sendable {
    case nonReactiveBC  // A + BC -> A + BC
    case reactiveAB  // A + BC -> AB + C
    case reactiveAC  // A + BC -> AC + B
    case dissociation  // A + BC -> A + B + C
    case unresolvedComplex  // still interacting or not yet separated
}

// Analytic Morse pair potential in kJ/mol; r in Angstrom. Shared by the
// asymptotic channel classification and the GPU physics tests.
public func morsePotentialKJPerMol(r: Double, parameters: LEPSParameters) -> Double {
    let x = r - Double(parameters.r_e)
    let exp1 = exp(-Double(parameters.alpha) * x)
    let exp2 = exp1 * exp1
    return Double(parameters.De) * (exp2 - 2.0 * exp1)
}

// Analytic Morse pair potential in Hartree; r in bohr. The exact Double
// diatomic limit of the LEPS surface (spectator at infinity), shared by the
// DVR/WKB cross-validation and the plotting tools.
public func morsePotentialHartree(rBohr: Double, parameters: LEPSParameters) -> Double {
    morsePotentialKJPerMol(r: rBohr * AtomicUnits.bohrToAngstrom, parameters: parameters)
        * AtomicUnits.kJPerMolToHartree
}

// Exact bare Morse bound spectrum in Hartree:
//     E_v = -(alpha^2 / 2mu) * (lambda - v - 1/2)^2,
//     lambda = sqrt(2 mu De) / alpha,
// with alpha in bohr^-1, De in Hartree and reducedMassAu in electron masses.
public func morseEigenenergyHartree(
    v: Int,
    reducedMassAu: Double,
    parameters: LEPSParameters
) -> Double {
    let alphaBohr = Double(parameters.alpha) * AtomicUnits.bohrToAngstrom
    let deHartree = Double(parameters.De) * AtomicUnits.kJPerMolToHartree
    let lambda = sqrt(2.0 * reducedMassAu * deHartree) / alphaBohr
    return -(alphaBohr * alphaBohr / (2.0 * reducedMassAu))
        * pow(lambda - Double(v) - 0.5, 2.0)
}

// Closed-form classical turning points (bohr) of the bare Morse potential at
// a bound energy -De < E < 0: y = exp(-alpha (r - re)) = 1 +/- sqrt(1 + E/De).
// Returns nil when energy lies outside the bound range (-De, 0).
public func morseTurningPointsBohr(
    energyHartree: Double,
    parameters: LEPSParameters
) -> (rIn: Double, rOut: Double)? {
    let alphaBohr = Double(parameters.alpha) * AtomicUnits.bohrToAngstrom
    let deHartree = Double(parameters.De) * AtomicUnits.kJPerMolToHartree
    let reBohr = Double(parameters.r_e) * AtomicUnits.angstromToBohr

    let sSquared = 1.0 + energyHartree / deHartree

    guard sSquared > 0.0, sSquared < 1.0 else {
        return nil
    }

    let s = sqrt(sSquared)

    return (
        reBohr - log(1.0 + s) / alphaBohr,
        reBohr - log(1.0 - s) / alphaBohr
    )
}

// Classify the asymptotic outcome of a 3-atom trajectory. Positions in
// Angstrom, momenta in amu * Angstrom / fs, masses in amu; all internal
// energies are evaluated in Double precision (kJ/mol). A channel is only
// assigned when the spectator is beyond separationCutoff from both partners
// and receding from the pair center of mass, while the partner pair is close
// and genuinely bound (negative Morse internal energy). Because the bound
// pair must satisfy r_ij < separationCutoff < r_ki, r_kj, at most one
// partition can match, so the check order introduces no channel priority
// bias.
public func classifyTrajectory(
    positions: [simd_float3],
    momenta: [simd_float3],
    masses: [Double],
    parameters: LEPSParameters,
    separationCutoff: Double = 5.0
) throws -> ProductChannel {
    guard positions.count == 3 else {
        throw LEPSQCTError.invalidAtomCount(
            expected: 3,
            actual: positions.count
        )
    }

    guard momenta.count == 3 else {
        throw LEPSQCTError.invalidAtomCount(
            expected: 3,
            actual: momenta.count
        )
    }

    guard masses.count == 3 else {
        throw LEPSQCTError.invalidAtomCount(
            expected: 3,
            actual: masses.count
        )
    }

    guard masses.allSatisfy({ $0.isFinite && $0 > 0.0 }) else {
        throw LEPSQCTError.invalidParameter(
            "every mass must be finite and greater than zero"
        )
    }

    guard separationCutoff.isFinite, separationCutoff > 0.0 else {
        throw LEPSQCTError.invalidParameter(
            "separationCutoff must be finite and greater than zero"
        )
    }

    let r = positions.map { simd_double3($0) }
    let p = momenta.map { simd_double3($0) }
    let v = (0..<3).map { p[$0] / masses[$0] }

    // internal energy of pair (i, j) in kJ/mol: relative kinetic energy
    // (1 amu * Angstrom^2 / fs^2 = 1e4 kJ/mol) plus the Morse potential
    func pairEnergy(_ i: Int, _ j: Int) -> Double {
        let mu = masses[i] * masses[j] / (masses[i] + masses[j])
        let dv = v[i] - v[j]
        let rij = simd_distance(r[i], r[j])

        return 0.5 * mu * simd_length_squared(dv) * 1.0e4
            + morsePotentialKJPerMol(r: rij, parameters: parameters)
    }

    // three-body dissociation: every pair beyond the cutoff and receding
    let pairs = [(0, 1), (1, 2), (0, 2)]
    var dissociated = true

    for (i, j) in pairs {
        let dr = r[i] - r[j]

        if simd_length(dr) <= separationCutoff
            || simd_dot(dr, v[i] - v[j]) <= 0.0
        {
            dissociated = false
            break
        }
    }

    if dissociated {
        return .dissociation
    }

    // atom + diatom partitions: spectator k receding from a bound pair (i, j)
    func isAsymptoticChannel(spectator k: Int, pair i: Int, _ j: Int) -> Bool {
        guard simd_distance(r[k], r[i]) > separationCutoff,
            simd_distance(r[k], r[j]) > separationCutoff,
            simd_distance(r[i], r[j]) < separationCutoff
        else {
            return false
        }

        let pairMass = masses[i] + masses[j]
        let rCM = (masses[i] * r[i] + masses[j] * r[j]) / pairMass
        let vCM = (p[i] + p[j]) / pairMass

        guard simd_dot(r[k] - rCM, v[k] - vCM) > 0.0 else {
            return false
        }

        return pairEnergy(i, j) < 0.0
    }

    if isAsymptoticChannel(spectator: 0, pair: 1, 2) {
        return .nonReactiveBC
    }

    if isAsymptoticChannel(spectator: 2, pair: 0, 1) {
        return .reactiveAB
    }

    if isAsymptoticChannel(spectator: 1, pair: 0, 2) {
        return .reactiveAC
    }

    return .unresolvedComplex
}

// Impact-parameter distribution of the incoming A + BC collision.
public enum ImpactParameterDistribution: Equatable, Sendable {
    case fixed(Double)  // Angstrom
    case diskUniform(bMax: Double)  // uniform over the collision disk, Angstrom
}

// Draw one impact parameter in Angstrom. Disk-uniform sampling uses
// b = bMax * sqrt(u), which spreads trajectories uniformly over the collision
// disk area (radial density P(b) = 2 b / bMax^2) — the weighting required for
// the integral cross section sigma(E) = pi * bMax^2 * P_r.
public func sampleImpactParameter<G: RandomNumberGenerator>(
    _ distribution: ImpactParameterDistribution,
    using generator: inout G
) throws -> Double {
    switch distribution {
    case .fixed(let b):
        guard b.isFinite, b >= 0.0 else {
            throw LEPSQCTError.invalidParameter(
                "fixed impact parameter must be finite and non-negative"
            )
        }

        return b

    case .diskUniform(let bMax):
        guard bMax.isFinite, bMax >= 0.0 else {
            throw LEPSQCTError.invalidParameter(
                "bMax must be finite and non-negative"
            )
        }

        let u = Double.random(in: 0.0...1.0, using: &generator)

        return bMax * sqrt(u)
    }
}

// Integral reaction cross section from a disk-uniform trajectory ensemble:
// sigma(E) = pi * bMax^2 * P_r with the binomial standard error of P_r scaled
// by the same disk area.
public struct CrossSectionEstimate: Equatable, Sendable {
    public let crossSection: Double  // Angstrom^2
    public let standardError: Double  // Angstrom^2 (binomial SE)
    public let probability: Double
    public let reactiveCount: Int
    public let validCount: Int
}

public func estimateCrossSection(
    reactiveCount: Int,
    validCount: Int,
    bMax: Double
) throws -> CrossSectionEstimate {
    guard validCount > 0 else {
        throw LEPSQCTError.invalidParameter(
            "validCount must be greater than zero"
        )
    }

    guard reactiveCount >= 0, reactiveCount <= validCount else {
        throw LEPSQCTError.invalidParameter(
            "reactiveCount must lie in 0...\(validCount)"
        )
    }

    guard bMax.isFinite, bMax >= 0.0 else {
        throw LEPSQCTError.invalidParameter(
            "bMax must be finite and non-negative"
        )
    }

    let p = Double(reactiveCount) / Double(validCount)
    let diskArea = Double.pi * bMax * bMax

    return CrossSectionEstimate(
        crossSection: diskArea * p,
        standardError: diskArea * sqrt(p * (1.0 - p) / Double(validCount)),
        probability: p,
        reactiveCount: reactiveCount,
        validCount: validCount
    )
}

// Batched conservation diagnostics over an ensemble of trajectories: energy,
// linear momentum, and angular momentum drift between the initial and final
// phase space.
public struct ConservationStats: Equatable, Sendable {
    public let maxEnergyDrift: Double  // kJ/mol
    public let rmsEnergyDrift: Double  // kJ/mol
    public let maxMomentumDrift: Double  // amu * Angstrom / fs
    public let maxAngularMomentumDrift: Double  // amu * Angstrom^2 / fs
}

// Evaluate conservation drift for a whole batch. Positions in Angstrom,
// momenta in amu * Angstrom / fs, masses in amu; every array holds
// trajectoryCount * 3 atoms in trajectory-major order. The potential energies
// come from exactly two batched GPU dispatches (initial and final); kinetic
// energies and the momentum sums are accumulated in Double precision
// (1 amu * Angstrom^2 / fs^2 = 1e4 kJ/mol).
public func evaluateConservationStats(
    calculator: LEPSPotentialCalculator,
    initialPositions: [simd_float3],
    initialMomenta: [simd_float3],
    finalPositions: [simd_float3],
    finalMomenta: [simd_float3],
    masses: [Double]
) throws -> ConservationStats {
    guard masses.count == 3 else {
        throw LEPSQCTError.invalidAtomCount(
            expected: 3,
            actual: masses.count
        )
    }

    guard masses.allSatisfy({ $0.isFinite && $0 > 0.0 }) else {
        throw LEPSQCTError.invalidParameter(
            "every mass must be finite and greater than zero"
        )
    }

    guard initialPositions.count == initialMomenta.count else {
        throw LEPSQCTError.mismatchedBufferCounts(
            positionsCount: initialPositions.count,
            momentaCount: initialMomenta.count
        )
    }

    guard finalPositions.count == finalMomenta.count else {
        throw LEPSQCTError.mismatchedBufferCounts(
            positionsCount: finalPositions.count,
            momentaCount: finalMomenta.count
        )
    }

    guard initialPositions.count == finalPositions.count else {
        throw LEPSQCTError.invalidParameter(
            "initial and final arrays must hold the same number of atoms"
        )
    }

    guard initialPositions.count > 0, initialPositions.count % 3 == 0 else {
        throw LEPSQCTError.invalidConfigurationCount(
            positionsCount: initialPositions.count,
            atomCount: 3
        )
    }

    // two batched GPU dispatches total, one per endpoint of the ensemble
    let initialPE = try calculator.calculateEnergy(initialPositions)
    let finalPE = try calculator.calculateEnergy(finalPositions)

    let trajectoryCount = initialPositions.count / 3

    var maxEnergyDrift = 0.0
    var sumSquaredEnergyDrift = 0.0
    var maxMomentumDrift = 0.0
    var maxAngularMomentumDrift = 0.0

    for t in 0..<trajectoryCount {
        let offset = t * 3

        var initialKE = 0.0
        var finalKE = 0.0
        var initialP = simd_double3.zero
        var finalP = simd_double3.zero
        var initialL = simd_double3.zero
        var finalL = simd_double3.zero

        for i in 0..<3 {
            let r0 = simd_double3(initialPositions[offset + i])
            let p0 = simd_double3(initialMomenta[offset + i])
            let r1 = simd_double3(finalPositions[offset + i])
            let p1 = simd_double3(finalMomenta[offset + i])

            initialKE += 0.5 * simd_length_squared(p0) / masses[i] * 1.0e4
            finalKE += 0.5 * simd_length_squared(p1) / masses[i] * 1.0e4

            initialP += p0
            finalP += p1

            initialL += simd_cross(r0, p0)
            finalL += simd_cross(r1, p1)
        }

        let energyDrift = abs(
            (finalKE + Double(finalPE[t])) - (initialKE + Double(initialPE[t]))
        )

        maxEnergyDrift = max(maxEnergyDrift, energyDrift)
        sumSquaredEnergyDrift += energyDrift * energyDrift
        maxMomentumDrift = max(maxMomentumDrift, simd_length(finalP - initialP))
        maxAngularMomentumDrift = max(
            maxAngularMomentumDrift,
            simd_length(finalL - initialL)
        )
    }

    return ConservationStats(
        maxEnergyDrift: maxEnergyDrift,
        rmsEnergyDrift: sqrt(sumSquaredEnergyDrift / Double(trajectoryCount)),
        maxMomentumDrift: maxMomentumDrift,
        maxAngularMomentumDrift: maxAngularMomentumDrift
    )
}