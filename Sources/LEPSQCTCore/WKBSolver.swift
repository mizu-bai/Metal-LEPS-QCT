import Foundation

public struct WKBState {
    public let rIn: Double
    public let rOut: Double
}

// WKB/Langer centrifugal barrier: (J + 1/2)^2 / (2 * mu * r^2).
// WKB quantization replaces J(J+1) with (J+1/2)^2 to correct for the
// behavior near the turning points; quasiclassical sampling reuses the
// same effective potential.
public func centrifugalLanger(
    J: Double,
    mu: Double,
    r: Double
) -> Double {
    return (J + 0.5) * (J + 0.5) / (2.0 * mu * r * r)
}

// Brent-Dekker root finding on [a, b]. Returns nil when f(a) and f(b) do
// not bracket a root.
func brentRoot(
    _ f: (Double) -> Double,
    a: Double,
    b: Double,
    xtol: Double
) -> Double? {
    var a = a
    var b = b
    var fa = f(a)
    var fb = f(b)

    if fa * fb > 0.0 {
        return nil
    }

    if fa == 0.0 {
        return a
    }

    if fb == 0.0 {
        return b
    }

    var c = a
    var fc = fa
    var d = b - a
    var e = d

    for _ in 0..<200 {
        if fb * fc > 0.0 {
            c = a
            fc = fa
            d = b - a
            e = d
        }

        if abs(fc) < abs(fb) {
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa
        }

        let tol1 = 2.0 * Double.ulpOfOne * abs(b) + 0.5 * xtol
        let xm = 0.5 * (c - b)

        if abs(xm) <= tol1 || fb == 0.0 {
            return b
        }

        if abs(e) >= tol1 && abs(fa) > abs(fb) {
            let s = fb / fa

            var p: Double
            var q: Double

            if a == c {
                p = 2.0 * xm * s
                q = 1.0 - s
            } else {
                let q1 = fa / fc
                let r = fb / fc
                p = s * (2.0 * xm * q1 * (q1 - r) - (b - a) * (r - 1.0))
                q = (q1 - 1.0) * (r - 1.0) * (s - 1.0)
            }

            if p > 0.0 {
                q = -q
            } else {
                p = -p
            }

            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)) {
                e = d
                d = p / q
            } else {
                d = xm
                e = d
            }
        } else {
            d = xm
            e = d
        }

        a = b
        fa = fb

        b += abs(d) > tol1 ? d : (xm > 0.0 ? tol1 : -tol1)
        fb = f(b)
    }

    return b
}

// Golden-section search for the minimum of a unimodal function on [a, b].
func minimizeScalarBounded(
    _ f: (Double) -> Double,
    a: Double,
    b: Double,
    xtol: Double
) -> (x: Double, value: Double) {
    var a = a
    var b = b

    let invphi = (sqrt(5.0) - 1.0) / 2.0
    let invphi2 = invphi * invphi

    var h = b - a
    let iterationCount = Int(ceil(log(xtol / h) / log(invphi)))

    var c = a + invphi2 * h
    var d = a + invphi * h
    var fc = f(c)
    var fd = f(d)

    for _ in 0..<iterationCount {
        if fc < fd {
            b = d
            d = c
            fd = fc
            h *= invphi
            c = a + invphi2 * h
            fc = f(c)
        } else {
            a = c
            c = d
            fc = fd
            h *= invphi
            d = a + invphi * h
            fd = f(d)
        }
    }

    let x = 0.5 * (a + b)

    return (x, f(x))
}

// WKB (Bohr-Sommerfeld) vibrational quantization on the Langer-corrected
// effective potential: solves
//     integral_{rIn}^{rOut} sqrt(2 mu (E - V_eff)) dr = pi (v + 1/2)
// for E and returns the quantized energy together with the classical
// turning points. All quantities in atomic units; potentialFn maps r
// (bohr) to potential energy (Hartree).
public func wkbSolve(
    diatomicState: DiatomicState,
    potentialFn: (Double) -> Double,
    rBounds: (Double, Double),
    numNodes: Int = 50
) throws -> (DiatomicState, WKBState) {
    guard diatomicState.v >= 0 else {
        throw LEPSQCTError.invalidParameter("v must be non-negative")
    }

    guard diatomicState.J.isFinite, diatomicState.J >= 0.0 else {
        throw LEPSQCTError.invalidParameter(
            "J must be finite and non-negative"
        )
    }

    guard
        diatomicState.reducedMass.isFinite,
        diatomicState.reducedMass > 0.0
    else {
        throw LEPSQCTError.invalidParameter(
            "reducedMass must be finite and greater than zero"
        )
    }

    guard
        rBounds.0.isFinite,
        rBounds.1.isFinite,
        rBounds.0 > 0.0,
        rBounds.0 < rBounds.1
    else {
        throw LEPSQCTError.invalidParameter(
            "rBounds must be finite with 0 < lower < upper"
        )
    }

    guard numNodes >= 2 else {
        throw LEPSQCTError.invalidParameter("numNodes must be at least 2")
    }

    let reducedMass = diatomicState.reducedMass

    func vEffective(_ r: Double) -> Double {
        return potentialFn(r)
            + centrifugalLanger(J: diatomicState.J, mu: reducedMass, r: r)
    }

    let minimum = minimizeScalarBounded(
        vEffective,
        a: rBounds.0,
        b: rBounds.1,
        xtol: 1.0e-10
    )

    let rEq = minimum.x
    let eMin = minimum.value

    // cap the search bracket at the lower boundary energy: for confining
    // potentials the outer boundary energy would otherwise lie beyond the
    // domain where turning points exist
    let eMax = min(vEffective(rBounds.0), vEffective(rBounds.1))

    func findTurningPoints(_ energy: Double) -> (rIn: Double, rOut: Double)? {
        let rIn = brentRoot(
            { r in vEffective(r) - energy },
            a: rBounds.0,
            b: rEq,
            xtol: 1.0e-12
        )

        let rOut = brentRoot(
            { r in vEffective(r) - energy },
            a: rEq,
            b: rBounds.1,
            xtol: 1.0e-12
        )

        guard let rIn = rIn, let rOut = rOut else {
            return nil
        }

        return (rIn, rOut)
    }

    // Gauss-Chebyshev nodes of the second kind on [-1, 1]; combined with the
    // (r - rIn) * (rOut - r) denominator below this removes the square-root
    // singularity of the integrand at the turning points analytically
    var xNodes = [Double](repeating: 0.0, count: numNodes)
    var wNodes = [Double](repeating: 0.0, count: numNodes)

    for i in 0..<numNodes {
        let theta = Double(i + 1) * Double.pi / Double(numNodes + 1)

        xNodes[i] = cos(theta)
        wNodes[i] = (Double.pi / Double(numNodes + 1)) * sin(theta) * sin(theta)
    }

    func calculateQuantumNumber(fromEnergy energy: Double) -> Double {
        guard let turningPoints = findTurningPoints(energy) else {
            // keeps the outer bracket valid when the turning points fail,
            // mirroring jaxqct's wkb_solve sentinel
            return -100.0
        }

        let rIn = turningPoints.rIn
        let rOut = turningPoints.rOut

        let rMid = 0.5 * (rIn + rOut)
        let rDiff = 0.5 * (rOut - rIn)

        var integralSum = 0.0

        for i in 0..<numNodes {
            let r = rMid + xNodes[i] * rDiff

            let diffs = max(energy - vEffective(r), 0.0)
            let denoms = (r - rIn) * (rOut - r)

            integralSum += wNodes[i] * sqrt(diffs / denoms)
        }

        return
            -0.5
            + (sqrt(2.0 * reducedMass) * (rDiff * rDiff) * integralSum)
                / Double.pi
    }

    let targetQuantumNumber = Double(diatomicState.v)

    let eOpt = brentRoot(
        {
            energy in
            calculateQuantumNumber(fromEnergy: energy) - targetQuantumNumber
        },
        a: eMin + 1.0e-08,
        b: eMax - 1.0e-08,
        xtol: 1.0e-10
    )

    guard let eOpt = eOpt else {
        throw LEPSQCTError.wkbRootNotFound(
            v: diatomicState.v,
            J: diatomicState.J,
            eMin: eMin,
            eMax: eMax
        )
    }

    guard let optimalTurningPoints = findTurningPoints(eOpt) else {
        throw LEPSQCTError.wkbTurningPointsNotBracketed(energy: eOpt)
    }

    let updatedDiatomicState = DiatomicState(
        v: diatomicState.v,
        J: diatomicState.J,
        reducedMass: diatomicState.reducedMass,
        energy: eOpt
    )

    let wkbState = WKBState(
        rIn: optimalTurningPoints.rIn,
        rOut: optimalTurningPoints.rOut
    )

    return (updatedDiatomicState, wkbState)
}
