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