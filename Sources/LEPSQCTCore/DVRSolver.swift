import Accelerate
import Foundation

public struct DiatomicState {
    public let v: Int
    public let J: Double
    public let reducedMass: Double
    public let energy: Double

    public init(v: Int, J: Double, reducedMass: Double, energy: Double) {
        self.v = v
        self.J = J
        self.reducedMass = reducedMass
        self.energy = energy
    }
}

public struct DVRState {
    public let rGrid: [Double]
    public let energies: [Double]
    // LAPACK dsyev_ returns eigenvectors in column-major order, so eigenstate
    // v at grid index i is wavefunctions[v * rGrid.count + i]. Each column is
    // scaled by 1 / sqrt(dr) so it is normalized on the grid:
    // sum_i |psi_v(r_i)|^2 * dr == 1.
    public let wavefunctions: [Double]
}

// Uniform interior-point grid for the sine-DVR convention above: returns
// interiorCount points rMin + dr * (i + 1) with dr = (rMax - rMin) /
// (interiorCount + 1), so the Dirichlet boundaries psi = 0 fall exactly on
// rMin and rMax.
public func makeDVRGrid(rMin: Double, rMax: Double, interiorCount: Int) throws -> [Double] {
    guard interiorCount >= 2 else {
        throw LEPSQCTError.invalidParameter(
            "interiorCount must be at least 2"
        )
    }

    guard rMin.isFinite, rMax.isFinite, rMin < rMax else {
        throw LEPSQCTError.invalidParameter(
            "rMin and rMax must be finite with rMin < rMax"
        )
    }

    let dr = (rMax - rMin) / Double(interiorCount + 1)

    return (0..<interiorCount).map { rMin + dr * Double($0 + 1) }
}

// Colbert-Miller sine-DVR on a uniform interior-point grid. Convention:
// rGrid supplies strictly interior, uniformly spaced points; Dirichlet
// boundary conditions (psi = 0) sit one spacing dr outside rGrid.first and
// rGrid.last, so the implicit box is [rGrid.first - dr, rGrid.last + dr].
// Use makeDVRGrid(rMin:rMax:interiorCount:) to build a grid whose implicit
// box boundaries land exactly on rMin and rMax.
public func dvrSolve(diatomicState: DiatomicState, rGrid: [Double], vGrid: [Double])
    throws -> (DiatomicState, DVRState)
{
    // 1. grid
    guard rGrid.count >= 2 else {
        throw LEPSQCTError.invalidParameter(
            "rGrid must contain at least two points"
        )
    }

    guard vGrid.count == rGrid.count else {
        throw LEPSQCTError.invalidParameter(
            "vGrid count \(vGrid.count) does not match rGrid count \(rGrid.count)"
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

    guard diatomicState.J.isFinite, diatomicState.J >= 0.0 else {
        throw LEPSQCTError.invalidParameter(
            "J must be finite and non-negative"
        )
    }

    guard diatomicState.v >= 0, diatomicState.v < rGrid.count else {
        throw LEPSQCTError.invalidParameter(
            "v must lie in 0..<\(rGrid.count)"
        )
    }

    let gridCount = rGrid.count
    let dr: Double = rGrid[1] - rGrid[0]

    guard dr.isFinite, dr > 0.0 else {
        throw LEPSQCTError.invalidParameter(
            "rGrid spacing must be finite and positive"
        )
    }

    for i in 1..<gridCount {
        guard abs((rGrid[i] - rGrid[i - 1]) - dr) <= 1.0e-6 * dr else {
            throw LEPSQCTError.invalidParameter(
                "rGrid must be uniformly spaced"
            )
        }
    }

    if diatomicState.J > 0.0 {
        guard rGrid.allSatisfy({ $0.isFinite && $0 > 0.0 }) else {
            throw LEPSQCTError.invalidParameter(
                "rGrid values must be finite and positive when J > 0"
            )
        }
    }

    // 2. Hamiltonian matrix
    var hMatrix = [Double](repeating: 0.0, count: gridCount * gridCount)

    let coefficient = 1.0 / (2.0 * diatomicState.reducedMass * dr * dr)

    for i in 0..<gridCount {
        let r = rGrid[i]

        // effective potential
        let vEffective =
            vGrid[i] + (diatomicState.J * (diatomicState.J + 1.0))
            / (2.0 * diatomicState.reducedMass * r * r)

        for j in 0..<gridCount {
            let index = i * gridCount + j

            if i == j {
                // diag terms
                let tDiag = coefficient * (Double.pi * Double.pi / 3.0)

                hMatrix[index] = tDiag + vEffective
            } else {
                // off-diag terms
                let diff = Double(i - j)
                let sign = ((i - j) % 2 == 0) ? 1.0 : -1.0
                let tOff = coefficient * sign * (2.0 / (diff * diff))

                hMatrix[index] = tOff
            }
        }
    }

    var jobz = Int8(UInt8(ascii: "V"))
    var uplo = Int8(UInt8(ascii: "U"))
    var nInt = __CLPK_integer(gridCount)
    var a = hMatrix
    var lda = nInt
    var eigenValues = [Double](repeating: 0.0, count: gridCount)

    var lworkQuery: Double = 0.0
    var lworkQueryInt = __CLPK_integer(-1)
    var info = __CLPK_integer(0)

    dsyev_(
        &jobz,
        &uplo,
        &nInt,
        &a,
        &lda,
        &eigenValues,
        &lworkQuery,
        &lworkQueryInt,
        &info
    )

    let lwork = Int(lworkQuery)

    guard info == 0, lwork > 0 else {
        throw LEPSQCTError.dvrDiagonalizationFailed(info: Int32(info))
    }

    var work = [Double](repeating: 0.0, count: lwork)
    var lworkInt = __CLPK_integer(lwork)

    info = 0

    dsyev_(
        &jobz,
        &uplo,
        &nInt,
        &a,
        &lda,
        &eigenValues,
        &work,
        &lworkInt,
        &info
    )

    guard info == 0 else {
        throw LEPSQCTError.dvrDiagonalizationFailed(info: Int32(info))
    }

    var wavefunctions = [Double](repeating: 0.0, count: gridCount * gridCount)

    for i in 0..<(gridCount * gridCount) {
        wavefunctions[i] = a[i] * 1.0 / sqrt(dr)
    }

    let updatedDiatomic = DiatomicState(
        v: diatomicState.v,
        J: diatomicState.J,
        reducedMass: diatomicState.reducedMass,
        energy: eigenValues[diatomicState.v]
    )

    let dvrState = DVRState(
        rGrid: rGrid,
        energies: eigenValues,
        wavefunctions: wavefunctions
    )

    return (updatedDiatomic, dvrState)
}
