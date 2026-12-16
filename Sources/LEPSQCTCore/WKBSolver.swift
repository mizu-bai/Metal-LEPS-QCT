import Foundation

public struct WKBState {
    public let rIn: Double
    public let rOut: Double
}

// WKB/Langer centrifugal barrier: (J + 1/2)^2 / (2 * mu * r^2).
// Convention used throughout this package: WKB quantization and radial CDF
// sampling run on the Langer effective potential, which replaces J(J+1) with
// (J+1/2)^2 to correct the behavior near the turning points. The 3D Cartesian
// embedding instead assigns the rigid-rotor angular momentum
// L = sqrt(J(J+1)), and the 3-body GPU dynamics use the bare LEPS potential
// with no centrifugal term at all. Embedded 3D diatomic internal energies
// therefore sit below E_WKB by the O(hbar^2) difference 1 / (8 * mu * r^2).
public func centrifugalLanger(
    J: Double,
    mu: Double,
    r: Double
) -> Double {
    return (J + 0.5) * (J + 0.5) / (2.0 * mu * r * r)
}

// Brent-Dekker root finding on [a, b]. Returns nil when f(a) and f(b) do
// not bracket a root, when either endpoint is NaN, or when the iteration
// limit is reached without convergence.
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

    if fa.isNaN || fb.isNaN {
        return nil
    }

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

    // iteration limit reached without meeting the convergence criterion:
    // report failure instead of returning an unconverged point
    return nil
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

// First local maximum of the effective potential beyond the well bottom.
// Returns (rMaxBound, .infinity) when the potential rises monotonically to
// the outer bound: no barrier, hence no second well hiding beyond it.
func findBarrier(
    vEffective: (Double) -> Double,
    rEq: Double,
    rMaxBound: Double
) -> (rOutMax: Double, vBarrier: Double) {
    let numScan = 512

    var grid = [Double](repeating: 0.0, count: numScan)
    var vals = [Double](repeating: 0.0, count: numScan)

    for i in 0..<numScan {
        grid[i] = rEq + (rMaxBound - rEq) * Double(i) / Double(numScan - 1)
        vals[i] = vEffective(grid[i])
    }

    // first point from which the potential falls again by more than
    // round-off: everything before it belongs to the rise out of the well
    var runningMax = vals[0]
    var descentIndex: Int? = nil

    for i in 0..<numScan {
        runningMax = max(runningMax, vals[i])

        if vals[i] < runningMax - 1.0e-8 * max(1.0, runningMax - vals[0]) {
            descentIndex = i
            break
        }
    }

    guard let k = descentIndex else {
        return (rMaxBound, Double.infinity)
    }

    var iTop = 0

    for i in 0...k {
        if vals[i] > vals[iTop] {
            iTop = i
        }
    }

    // refine the maximum on the grid interval around the peak
    let refinement = minimizeScalarBounded(
        { -vEffective($0) },
        a: grid[max(iTop - 1, 0)],
        b: grid[min(iTop + 1, numScan - 1)],
        xtol: 1.0e-10
    )

    let rBarrier = refinement.x

    return (rBarrier, vEffective(rBarrier))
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

    // at high J the centrifugal barrier separates the bound well from the
    // outer asymptote, so V_eff is not unimodal on the full rBounds; locate
    // the well on a coarse grid first, then refine inside the bracketing
    // interval so the golden-section search stays unimodal
    let numMinScan = 256

    var minGrid = [Double](repeating: 0.0, count: numMinScan)
    var minVals = [Double](repeating: 0.0, count: numMinScan)
    var iMin = 0

    for i in 0..<numMinScan {
        minGrid[i] = rBounds.0 + (rBounds.1 - rBounds.0) * Double(i)
            / Double(numMinScan - 1)
        minVals[i] = vEffective(minGrid[i])

        if minVals[i] < minVals[iMin] {
            iMin = i
        }
    }

    let minimum = minimizeScalarBounded(
        vEffective,
        a: minGrid[max(iMin - 1, 0)],
        b: minGrid[min(iMin + 1, numMinScan - 1)],
        xtol: 1.0e-10
    )

    let rEq = minimum.x
    let eMin = minimum.value

    // bound-state ceiling: the lowest of the inner wall, the bare-potential
    // asymptote at the outer bound (a centrifugal barrier above the asymptote
    // only traps shape resonances), and the first centrifugal barrier top
    let (rOutMax, vBarrier) = findBarrier(
        vEffective: vEffective,
        rEq: rEq,
        rMaxBound: rBounds.1
    )

    let vWall = vEffective(rBounds.0)
    let vAsym = potentialFn(rBounds.1)
    let limit = min(vWall, vAsym, vBarrier)
    let eCeiling = limit - 1.0e-6

    guard rBounds.0 < rEq, rEq < rOutMax, eCeiling > eMin else {
        throw LEPSQCTError.wkbRootNotFound(
            v: diatomicState.v,
            J: diatomicState.J,
            eMin: eMin,
            eMax: eCeiling
        )
    }

    func findTurningPoints(_ energy: Double) -> (rIn: Double, rOut: Double)? {
        let rIn = brentRoot(
            { r in vEffective(r) - energy },
            a: rBounds.0,
            b: rEq,
            xtol: 1.0e-12
        )

        // the outer turning point is searched only up to the barrier top, so
        // a level below a barrier can never pick up a turning point beyond it
        let rOut = brentRoot(
            { r in vEffective(r) - energy },
            a: rEq,
            b: rOutMax,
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

    func calculateQuantumNumber(fromEnergy energy: Double) -> Double? {
        guard let turningPoints = findTurningPoints(energy) else {
            // no classical turning points at this energy: past the barrier,
            // outside rBounds, or below the well bottom
            return nil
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

    // v(E) grows monotonically with E, so one cosine-spaced scan between the
    // well bottom and the ceiling brackets the target level; the grid is
    // dense at both ends where v(E) changes fastest (the square-root onset
    // at the bottom, the level crowding near the top)
    let numScan = 128

    var eScan = [Double](repeating: 0.0, count: numScan)
    var vScan = [Double](repeating: 0.0, count: numScan)
    var validCount = 0

    for k in 0..<numScan {
        // the first point sits a hair above the minimum, where v -> -1/2
        let s =
            k == 0
            ? 1.0e-6
            : 0.5 * (1.0 - cos(Double.pi * Double(k) / Double(numScan - 1)))

        eScan[k] = eMin + (eCeiling - eMin) * s

        guard let v = calculateQuantumNumber(fromEnergy: eScan[k]) else {
            break
        }

        vScan[k] = v
        validCount = k + 1

        // every level up to the target is bracketed by a strict sign change
        // once the scan has gone past it: no need to climb to the ceiling
        if k >= 1 && v >= targetQuantumNumber + 1.0e-3 {
            break
        }
    }

    // quadrature jitter must never make v(E) decrease, or the located
    // bracket could lack a sign change
    for k in 1..<max(validCount, 1) {
        vScan[k] = max(vScan[k], vScan[k - 1])
    }

    var bracketIndex: Int? = nil

    for k in 0..<validCount {
        if vScan[k] >= targetQuantumNumber {
            bracketIndex = k
            break
        }
    }

    guard let k = bracketIndex, k > 0 else {
        throw LEPSQCTError.wkbRootNotFound(
            v: diatomicState.v,
            J: diatomicState.J,
            eMin: eMin,
            eMax: eCeiling
        )
    }

    let eOpt = brentRoot(
        { energy in
            guard let v = calculateQuantumNumber(fromEnergy: energy) else {
                return Double.nan
            }

            return v - targetQuantumNumber
        },
        a: eScan[k - 1],
        b: eScan[k],
        xtol: 1.0e-12
    )

    guard let eOpt = eOpt else {
        throw LEPSQCTError.wkbRootNotFound(
            v: diatomicState.v,
            J: diatomicState.J,
            eMin: eMin,
            eMax: eCeiling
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
