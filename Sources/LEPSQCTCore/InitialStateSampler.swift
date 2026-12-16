import Foundation
import simd

public class InitialStateSampler {
    private var J: Double = 0.0
    private var masses: [Double] = []
    public var pool: [(r: Double, p: Double)] = []

    public init() {}

    public func prepare(
        v: Int,
        J: Double,
        diatomicPotential: (Double) -> Double,
        masses: [Double]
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

        let massB = masses[1]
        let massC = masses[2]

        let BCReducedMassAmu = (massB * massC) / (massB + massC)
        let BCReducedMassAu = BCReducedMassAmu * AtomicUnits.amuToAu

        // H2's Morse curve only crosses V = 0 at 0.384 Angstrom, so the lower
        // bound must sit inside the repulsive wall; jaxqct's 0.5 Angstrom
        // default leaves the turning points unbracketed for every bound state
        let rLowerBohr = 0.3 * AtomicUnits.angstromToBohr
        let rUpperBohr = 10.0 * AtomicUnits.angstromToBohr

        let initialDiatomicState = DiatomicState(
            v: v,
            J: J,
            reducedMass: BCReducedMassAu,
            energy: 0.0
        )

        let (finalDiatomicState, wkbState) = try wkbSolve(
            diatomicState: initialDiatomicState,
            potentialFn: diatomicPotential,
            rBounds: (rLowerBohr, rUpperBohr)
        )

        let pool = generateVibrationalPool(
            state: finalDiatomicState,
            wkbState: wkbState,
            potentialFn: diatomicPotential
        )

        // publish state only after validation and the WKB solve succeeded
        self.J = J
        self.masses = masses
        self.pool = pool
    }

    public func sample(
        collisionEnergy: Double,
        impactParameter: Double,
        initialSeparation: Double
    ) throws -> (positions: [simd_float3], momenta: [simd_float3]) {
        guard !pool.isEmpty, masses.count == 3,
            let sample = pool.randomElement()
        else {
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
        let massA = masses[0]
        let massB = masses[1]
        let massC = masses[2]

        let totalMass = massA + massB + massC

        let r0 = sample.r * AtomicUnits.bohrToAngstrom
        let p0 =
            sample.p * AtomicUnits.auToAmu * AtomicUnits.bohrToAngstrom
            / AtomicUnits.auToFs

        // spherical coordinates
        let cosTheta = Double.random(in: -1.0...1.0)
        let sinTheta = sqrt(1.0 - cosTheta * cosTheta)
        let phi = Double.random(in: 0.0...(2.0 * Double.pi))

        let e = simd_double3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta)

        let relativePositionB = -e * (massC / (massB + massC)) * r0
        let relativePositionC = e * (massB / (massB + massC)) * r0

        let vibrationalMomentaB = -e * p0
        let vibrationalMomentaC = e * p0

        var rotationalMomentaB = simd_double3.zero
        var rotationalMomentaC = simd_double3.zero

        if J > 0.0 {
            var randomVector = simd_double3(
                Double.random(in: -1.0...1.0),
                Double.random(in: -1.0...1.0),
                Double.random(in: -1.0...1.0)
            )

            while simd_length(randomVector) < 1.0e-04 {
                randomVector = simd_double3(
                    Double.random(in: -1.0...1.0),
                    Double.random(in: -1.0...1.0),
                    Double.random(in: -1.0...1.0)
                )
            }

            let normal = simd_normalize(simd_cross(e, randomVector))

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
        let impactPhi = Double.random(in: 0...(2.0 * Double.pi))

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

    private func effectivePotential(
        r: Double,
        J: Double,
        reducedMass: Double,
        potentialFn: (Double) -> Double
    ) -> Double {
        let vPotential = potentialFn(r)
        let vCentrifugal = centrifugalLanger(J: J, mu: reducedMass, r: r)
        return vPotential + vCentrifugal
    }

    private func calculateRadialForce(
        r: Double,
        J: Double,
        reducedMass: Double,
        potentialFn: (Double) -> Double
    ) -> Double {
        // wide enough that float32 noise in the GPU potential evaluation
        // stays subdominant in the central difference
        let eps: Double = 1.0e-03

        return
            -(effectivePotential(
                r: r + eps,
                J: J,
                reducedMass: reducedMass,
                potentialFn: potentialFn
            )
            - effectivePotential(
                r: r - eps,
                J: J,
                reducedMass: reducedMass,
                potentialFn: potentialFn
            ))
            / (2.0 * eps)
    }

    private func generateVibrationalPool(
        state: DiatomicState,
        wkbState: WKBState,
        potentialFn: (Double) -> Double
    ) -> [(r: Double, p: Double)] {
        let reducedMass = state.reducedMass

        // start at the outer turning point with zero momentum, exactly on the
        // energy shell
        var r = wkbState.rOut
        var momenta = 0.0

        var pool: [(r: Double, p: Double)] = []

        // propagate
        let timeStep = 0.2  // time in atomic unit

        // the finite-difference force integrates a slightly smoothed
        // potential, so the returning trajectory turns around a hair inside
        // rOut; terminate once it has crossed the well and comes back within
        // this tolerance of the starting point
        let turnTolerance = 1.0e-3  // bohr
        let rMidWell = 0.5 * (wkbState.rIn + wkbState.rOut)
        var hasTurned = false

        for _ in 0..<20000 {
            pool.append((r, momenta))

            let radialForce = calculateRadialForce(
                r: r,
                J: state.J,
                reducedMass: reducedMass,
                potentialFn: potentialFn
            )

            // a(t) = f(t) / m
            let acceleration = radialForce / reducedMass

            // x(t + dt) = x(t) + v * dt + 1/2 * a * dt * dt
            let rNext =
                r + (momenta / reducedMass) * timeStep + 0.5 * acceleration
                * timeStep * timeStep

            let radialForceNext = calculateRadialForce(
                r: rNext,
                J: state.J,
                reducedMass: reducedMass,
                potentialFn: potentialFn
            )

            // p(t + dt) = p(t) + 0.5 * (f(t) + f(t + dt)) * dt
            let momentaNext =
                momenta + 0.5 * (radialForce + radialForceNext) * timeStep

            if rNext < rMidWell {
                hasTurned = true
            }

            // one full oscillation ends when the trajectory first returns to
            // the outer turning point
            if hasTurned && rNext >= wkbState.rOut - turnTolerance {
                break
            }

            r = rNext
            momenta = momentaNext
        }

        return pool
    }
}
