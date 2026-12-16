import Foundation
import simd

public class InitialStateSampler {
    // immutable sampling tables built by prepare(...); sample(...) only reads
    // them, so concurrent sampling after preparation is thread-safe
    private struct PreparedState {
        let J: Double
        let masses: [Double]
        let reducedMass: Double  // BC reduced mass, atomic units
        let energy: Double  // WKB level energy, Hartree
        let rMid: Double  // bohr
        let rDiff: Double  // bohr
        let thetaGrid: [Double]
        let vEffGrid: [Double]
        let cdf: [Double]
    }

    private var preparedState: PreparedState?

    public private(set) var quantizedState: DiatomicState?
    public private(set) var wkbState: WKBState?

    public init() {}

    public func prepare(
        v: Int,
        J: Double,
        diatomicPotential: (Double) -> Double,
        masses: [Double],
        rBounds: (Double, Double)? = nil,
        numGridPoints: Int = 1000
    ) throws {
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

        guard v >= 0 else {
            throw LEPSQCTError.invalidParameter("v must be non-negative")
        }

        guard J.isFinite, J >= 0.0 else {
            throw LEPSQCTError.invalidParameter(
                "J must be finite and non-negative"
            )
        }

        guard numGridPoints >= 16 else {
            throw LEPSQCTError.invalidParameter(
                "numGridPoints must be at least 16"
            )
        }

        let massB = masses[1]
        let massC = masses[2]

        let bcReducedMassAu = (massB * massC) / (massB + massC)
            * AtomicUnits.amuToAu

        // H2's Morse curve only crosses V = 0 at 0.384 Angstrom, so the lower
        // bound must sit inside the repulsive wall; jaxqct's 0.5 Angstrom
        // default leaves the turning points unbracketed for every bound state
        let bounds = rBounds ?? (
            0.3 * AtomicUnits.angstromToBohr, 10.0 * AtomicUnits.angstromToBohr
        )

        let (quantized, wkb) = try wkbSolve(
            diatomicState: DiatomicState(
                v: v,
                J: J,
                reducedMass: bcReducedMassAu,
                energy: 0.0
            ),
            potentialFn: diatomicPotential,
            rBounds: bounds
        )

        // angle-variable CDF: r(theta) = rMid + rDiff * cos(theta) with
        // theta in [0, pi]; the classical radial density P(r) ~ 1/|v(r)|
        // becomes P(theta) ~ sin(theta) / sqrt(E - V_eff(r(theta)))
        let eps = 1.0e-5
        let rMid = 0.5 * (wkb.rIn + wkb.rOut)
        let rDiff = 0.5 * (wkb.rOut - wkb.rIn)

        var thetaGrid = [Double](repeating: 0.0, count: numGridPoints)
        var vEffGrid = [Double](repeating: 0.0, count: numGridPoints)
        var pdf = [Double](repeating: 0.0, count: numGridPoints)

        for i in 0..<numGridPoints {
            let theta = eps + (Double.pi - 2.0 * eps) * Double(i)
                / Double(numGridPoints - 1)
            let r = rMid + rDiff * cos(theta)

            thetaGrid[i] = theta
            // evaluated once here so sample() never calls the potential again
            vEffGrid[i] = diatomicPotential(r)
                + centrifugalLanger(J: J, mu: bcReducedMassAu, r: r)
            pdf[i] = sin(theta) / sqrt(max(quantized.energy - vEffGrid[i], 1.0e-14))
        }

        // normalized trapezoidal CDF over the uniform theta grid
        var cdf = [Double](repeating: 0.0, count: numGridPoints)

        for i in 1..<numGridPoints {
            cdf[i] = cdf[i - 1] + 0.5 * (pdf[i - 1] + pdf[i])
                * (thetaGrid[i] - thetaGrid[i - 1])
        }

        let norm = cdf[numGridPoints - 1]

        for i in 0..<numGridPoints {
            cdf[i] /= norm
        }

        cdf[numGridPoints - 1] = 1.0

        // publish state only after validation, the WKB solve and the CDF
        // construction all succeeded
        self.quantizedState = quantized
        self.wkbState = wkb
        self.preparedState = PreparedState(
            J: J,
            masses: masses,
            reducedMass: bcReducedMassAu,
            energy: quantized.energy,
            rMid: rMid,
            rDiff: rDiff,
            thetaGrid: thetaGrid,
            vEffGrid: vEffGrid,
            cdf: cdf
        )
    }

    // one internal (r, p) point of the BC pair in atomic units (bohr, atomic
    // momentum), drawn from the angle-variable CDF on the Langer WKB shell
    public func sampleInternal<G: RandomNumberGenerator>(
        using generator: inout G
    ) throws -> (r: Double, p: Double) {
        guard let state = preparedState else {
            throw LEPSQCTError.notPrepared("InitialStateSampler")
        }

        let u = Double.random(in: 0.0...1.0, using: &generator)

        // binary search for the CDF bracket [lo, hi] containing u
        var lo = 0
        var hi = state.cdf.count - 1

        while hi - lo > 1 {
            let mid = (lo + hi) / 2

            if state.cdf[mid] <= u {
                lo = mid
            } else {
                hi = mid
            }
        }

        let cdfLo = state.cdf[lo]
        let cdfHi = state.cdf[hi]
        let fraction = cdfHi > cdfLo ? (u - cdfLo) / (cdfHi - cdfLo) : 0.0

        let theta = state.thetaGrid[lo] + fraction
            * (state.thetaGrid[hi] - state.thetaGrid[lo])
        let vEff = state.vEffGrid[lo] + fraction
            * (state.vEffGrid[hi] - state.vEffGrid[lo])

        let r = state.rMid + state.rDiff * cos(theta)
        let ke = max(state.energy - vEff, 0.0)
        let pMag = sqrt(2.0 * state.reducedMass * ke)
        let sign = Double.random(in: 0.0..<1.0, using: &generator) < 0.5 ? -1.0 : 1.0

        return (r: r, p: sign * pMag)
    }

    public func sampleInternal() throws -> (r: Double, p: Double) {
        var generator = SystemRandomNumberGenerator()
        return try sampleInternal(using: &generator)
    }

    public func sample<G: RandomNumberGenerator>(
        collisionEnergy: Double,
        impactParameter: Double,
        initialSeparation: Double,
        using generator: inout G
    ) throws -> (positions: [simd_float3], momenta: [simd_float3]) {
        guard let state = preparedState else {
            throw LEPSQCTError.notPrepared("InitialStateSampler")
        }

        guard collisionEnergy.isFinite, collisionEnergy >= 0.0 else {
            throw LEPSQCTError.invalidParameter(
                "collisionEnergy must be finite and non-negative"
            )
        }

        guard impactParameter.isFinite, impactParameter >= 0.0 else {
            throw LEPSQCTError.invalidParameter(
                "impactParameter must be finite and non-negative"
            )
        }

        guard initialSeparation.isFinite, initialSeparation > 0.0 else {
            throw LEPSQCTError.invalidParameter(
                "initialSeparation must be finite and greater than zero"
            )
        }

        // assuming A + BC -> ...
        let masses = state.masses
        let J = state.J

        let massA = masses[0]
        let massB = masses[1]
        let massC = masses[2]

        let totalMass = massA + massB + massC

        let internalSample = try sampleInternal(using: &generator)

        let r0 = internalSample.r * AtomicUnits.bohrToAngstrom
        let p0 =
            internalSample.p * AtomicUnits.auToAmu * AtomicUnits.bohrToAngstrom
            / AtomicUnits.auToFs

        // spherical coordinates
        let cosTheta = Double.random(in: -1.0...1.0, using: &generator)
        let sinTheta = sqrt(1.0 - cosTheta * cosTheta)
        let phi = Double.random(in: 0.0...(2.0 * Double.pi), using: &generator)

        let e = simd_double3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta)

        let relativePositionB = -e * (massC / (massB + massC)) * r0
        let relativePositionC = e * (massB / (massB + massC)) * r0

        let vibrationalMomentaB = -e * p0
        let vibrationalMomentaC = e * p0

        var rotationalMomentaB = simd_double3.zero
        var rotationalMomentaC = simd_double3.zero

        if J > 0.0 {
            // deterministic orthonormal basis perpendicular to e, then a
            // uniform rotation-plane angle: the normal is isotropic on the
            // sphere and never degenerates when e is collinear with an axis
            let helper = abs(e.x) < 0.9
                ? simd_double3(1.0, 0.0, 0.0)
                : simd_double3(0.0, 1.0, 0.0)
            let t1 = simd_normalize(simd_cross(e, helper))
            let t2 = simd_cross(e, t1)

            let psi = Double.random(
                in: 0.0..<(2.0 * Double.pi),
                using: &generator
            )
            let normal = cos(psi) * t1 + sin(psi) * t2

            // rigid-rotor angular momentum in the 3D Cartesian embedding
            let L =
                sqrt(J * (J + 1.0)) * AtomicUnits.auToAmu
                * AtomicUnits.bohrToAngstrom * AtomicUnits.bohrToAngstrom
                / AtomicUnits.auToFs

            let relativeMomenta = simd_cross(normal, e) * (L / r0)

            rotationalMomentaB = -relativeMomenta
            rotationalMomentaC = relativeMomenta
        }

        let relativeMomentaB = vibrationalMomentaB + rotationalMomentaB
        let relativeMomentaC = vibrationalMomentaC + rotationalMomentaC

        // A
        let impactPhi = Double.random(
            in: 0...(2.0 * Double.pi),
            using: &generator
        )

        let relativePositionA = simd_double3(
            impactParameter * cos(impactPhi),
            impactParameter * sin(impactPhi),
            initialSeparation
        )

        let reducedMassCollision = massA * (massB + massC) / totalMass

        let relativeVelocity = sqrt(
            2.0 * collisionEnergy * 1.0e-04 / reducedMassCollision
        )

        let relativeMomentaA = simd_double3(0.0, 0.0, -massA * relativeVelocity)

        // COM
        let centerOfMassPosition =
            (relativePositionA * massA
                + relativePositionB * massB
                + relativePositionC * massC) / totalMass
        let centerOfMassMomentum =
            relativeMomentaA + relativeMomentaB + relativeMomentaC
        let centerOfMassVelocity = centerOfMassMomentum / totalMass

        let finalPositionA = relativePositionA - centerOfMassPosition
        let finalPositionB = relativePositionB - centerOfMassPosition
        let finalPositionC = relativePositionC - centerOfMassPosition

        let finalMomentaA = relativeMomentaA - centerOfMassVelocity * massA
        let finalMomentaB = relativeMomentaB - centerOfMassVelocity * massB
        let finalMomentaC = relativeMomentaC - centerOfMassVelocity * massC

        let positions = [
            simd_float3(finalPositionA),
            simd_float3(finalPositionB),
            simd_float3(finalPositionC),
        ]

        let momenta = [
            simd_float3(finalMomentaA),
            simd_float3(finalMomentaB),
            simd_float3(finalMomentaC),
        ]

        return (positions: positions, momenta: momenta)
    }

    public func sample(
        collisionEnergy: Double,
        impactParameter: Double,
        initialSeparation: Double
    ) throws -> (positions: [simd_float3], momenta: [simd_float3]) {
        var generator = SystemRandomNumberGenerator()
        return try sample(
            collisionEnergy: collisionEnergy,
            impactParameter: impactParameter,
            initialSeparation: initialSeparation,
            using: &generator
        )
    }
}