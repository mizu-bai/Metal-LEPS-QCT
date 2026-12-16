import simd
import Testing

@testable import LEPSQCTCore

// Model systems with exactly known quantum spectra, used as oracles for the
// WKB and DVR solvers and the vibrational sampling. All quantities in atomic
// units unless noted.
//
// Note on conventions: the WKB solver quantizes on the Langer-corrected
// effective potential (J + 1/2)^2 / (2 mu r^2), so its energies sit slightly
// above the bare-potential spectrum (by ~ 7e-5 Hartree for these systems).
// The bare-potential closed forms below are therefore oracles for the DVR
// (which uses J(J+1) = 0 at J = 0), while the WKB solver is checked against
// the DVR run on the same Langer-corrected potential and against an
// independent high-precision reference.

private let reducedMass = 0.504 * AtomicUnits.amuToAu  // H2-like, me

// Morse curve with the H2 parameters of the LEPS surface
private let morseDe = 457.7 * AtomicUnits.kJPerMolToHartree
private let morseAlpha = 1.942 * AtomicUnits.bohrToAngstrom  // bohr^-1
private let morseRe = 0.741 * AtomicUnits.angstromToBohr  // bohr

private func morsePotential(_ r: Double) -> Double {
    let e = exp(-morseAlpha * (r - morseRe))
    return morseDe * (e * e - 2.0 * e)
}

// exact Morse bound spectrum: E_v = -(alpha^2 / 2mu) * (lambda - v - 1/2)^2;
// the WKB quantization condition is exact for the bare Morse potential, and
// the turning points follow from y = exp(-alpha (r - re)) = 1 +/- sqrt(1+E/De)
private func morseEigenenergy(_ v: Int) -> Double {
    let lambda = sqrt(2.0 * reducedMass * morseDe) / morseAlpha
    return -(morseAlpha * morseAlpha / (2.0 * reducedMass))
        * pow(lambda - Double(v) - 0.5, 2.0)
}

// harmonic oscillator: bare-potential spectrum E_v = (v + 1/2) omega
private let harmonicOmega = 0.02  // Hartree
private let harmonicR0 = 1.4  // bohr

private func harmonicPotential(_ r: Double) -> Double {
    0.5 * reducedMass * harmonicOmega * harmonicOmega
        * (r - harmonicR0) * (r - harmonicR0)
}

private func harmonicEigenenergy(_ v: Int) -> Double {
    (Double(v) + 0.5) * harmonicOmega
}

// Langer centrifugal at J = 0; the WKB solver adds this internally, the DVR
// tests add it through the potential grid (whose own J(J+1) term vanishes)
private func langerCentrifugal(_ r: Double) -> Double {
    centrifugalLanger(J: 0.0, mu: reducedMass, r: r)
}

private let morseBounds = (
    0.3 * AtomicUnits.angstromToBohr, 10.0 * AtomicUnits.angstromToBohr
)

private func dvrEnergy(
    v: Int,
    potential: (Double) -> Double,
    rMin: Double,
    rMax: Double,
    pointCount: Int
) throws -> Double {
    // legacy endpoint-inclusive grid on [rMin, rMax], expressed in the
    // interior-point convention: pointCount interior points on the box
    // expanded by one spacing, so the Dirichlet boundaries stay one spacing
    // outside rMin and rMax and the historical accuracy margins are preserved
    let dr = (rMax - rMin) / Double(pointCount - 1)
    let rGrid = try makeDVRGrid(
        rMin: rMin - dr,
        rMax: rMax + dr,
        interiorCount: pointCount
    )

    let state = DiatomicState(v: v, J: 0.0, reducedMass: reducedMass, energy: 0.0)
    let (result, _) = try dvrSolve(
        diatomicState: state,
        rGrid: rGrid,
        vGrid: rGrid.map(potential)
    )

    return result.energy
}

@Suite("DVR solver")
struct DVRSolverTests {

    @Test("harmonic oscillator, exact spectrum", arguments: [0, 1, 2, 3])
    func harmonic(v: Int) throws {
        let energy = try dvrEnergy(
            v: v,
            potential: harmonicPotential,
            rMin: 0.2,
            rMax: 2.6,
            pointCount: 400
        )

        #expect(abs(energy - harmonicEigenenergy(v)) < 1.0e-7)
    }

    @Test("Morse curve, closed-form spectrum", arguments: [0, 1, 7, 15])
    func morse(v: Int) throws {
        let energy = try dvrEnergy(
            v: v,
            potential: morsePotential,
            rMin: 0.25 * AtomicUnits.angstromToBohr,
            rMax: 6.0 * AtomicUnits.angstromToBohr,
            pointCount: 800
        )

        #expect(abs(energy - morseEigenenergy(v)) < 1.0e-5)
    }

    // Column-major eigenvector layout and grid normalization on the Morse
    // curve. The box reaches down to 0.18 Angstrom so both eigenstates have
    // decayed well below the edge tolerances at the repulsive-wall boundary.
    @Test("Morse wavefunctions are column-major, normalized, and carry v nodes", arguments: [0, 8])
    func morseWavefunctionLayout(v: Int) throws {
        let rMin = 0.18 * AtomicUnits.angstromToBohr
        let rMax = 6.0 * AtomicUnits.angstromToBohr
        let pointCount = 800
        let dr = (rMax - rMin) / Double(pointCount - 1)
        let rGrid = try makeDVRGrid(
            rMin: rMin - dr,
            rMax: rMax + dr,
            interiorCount: pointCount
        )

        let state = DiatomicState(v: v, J: 0.0, reducedMass: reducedMass, energy: 0.0)
        let (_, dvr) = try dvrSolve(
            diatomicState: state,
            rGrid: rGrid,
            vGrid: rGrid.map(morsePotential)
        )

        // LAPACK dsyev_ stores eigenvectors column-major: eigenstate v at grid
        // index i lives at wavefunctions[v * pointCount + i]
        let psi = (0..<pointCount).map { dvr.wavefunctions[v * pointCount + $0] }

        // normalization on the grid: sum_i |psi_v(r_i)|^2 * dr == 1
        let norm = psi.reduce(0.0) { $0 + $1 * $1 } * dr
        #expect(abs(norm - 1.0) < 1.0e-10)

        // both eigenstates vanish at the grid edges
        let edgeTolerance = v == 0 ? 1.0e-6 : 1.0e-4
        #expect(abs(psi[0]) < edgeTolerance)
        #expect(abs(psi[pointCount - 1]) < edgeTolerance)

        // interior sign changes equal v (v + 1 lobes); skip the numerical-noise
        // floor in the deep forbidden tail where the true amplitude is ~0
        var signChanges = 0
        var lastSign = 0
        for value in psi where abs(value) > 1.0e-8 {
            let sign = value > 0.0 ? 1 : -1
            if lastSign != 0 && sign != lastSign {
                signChanges += 1
            }
            lastSign = sign
        }
        #expect(signChanges == v)

        if v == 0 {
            // the nodeless ground state peaks near r_e
            let peakIndex = psi.enumerated()
                .max(by: { abs($0.element) < abs($1.element) })!.offset
            #expect(abs(rGrid[peakIndex] - morseRe) < 0.05 * AtomicUnits.angstromToBohr)
        }
    }
}

@Suite("WKB solver")
struct WKBSolverTests {

    // Independent high-precision reference for v = 0 on the H2 Morse curve,
    // computed with a 40,000-node turning-point-regularized quadrature of the
    // same quantization integral in float64 (includes the Langer correction)
    private static let referenceEnergyKJPerMol = -431.617_811_965_3
    private static let referenceRIn = 0.631_244_4  // Angstrom
    private static let referenceROut = 0.881_048_2  // Angstrom

    @Test("Morse v = 0 matches the high-precision reference")
    func morseReference() throws {
        let state = DiatomicState(v: 0, J: 0.0, reducedMass: reducedMass, energy: 0.0)
        let (result, turningPoints) = try wkbSolve(
            diatomicState: state,
            potentialFn: morsePotential,
            rBounds: morseBounds
        )

        #expect(
            abs(result.energy * AtomicUnits.HartreeToKJPerMol
                - Self.referenceEnergyKJPerMol) < 1.0e-5
        )
        // wkbSolve returns bohr; the reference values are Angstrom
        #expect(
            abs(turningPoints.rIn * AtomicUnits.bohrToAngstrom
                - Self.referenceRIn) < 1.0e-6
        )
        #expect(
            abs(turningPoints.rOut * AtomicUnits.bohrToAngstrom
                - Self.referenceROut) < 1.0e-6
        )
    }

    // WKB quantizes on Morse + Langer; the DVR is given the same effective
    // potential through its grid, so both numbers must agree to numerical
    // precision
    @Test("Morse curve agrees with DVR on the Langer potential", arguments: [0, 1, 7, 15])
    func morseAgainstDVR(v: Int) throws {
        let state = DiatomicState(v: v, J: 0.0, reducedMass: reducedMass, energy: 0.0)

        let (wkb, _) = try wkbSolve(
            diatomicState: state,
            potentialFn: morsePotential,
            rBounds: morseBounds
        )

        let dvr = try dvrEnergy(
            v: v,
            potential: { morsePotential($0) + langerCentrifugal($0) },
            rMin: 0.25 * AtomicUnits.angstromToBohr,
            rMax: 6.0 * AtomicUnits.angstromToBohr,
            pointCount: 800
        )

        #expect(abs(wkb.energy - dvr) < (v == 15 ? 1.0e-5 : 1.0e-7))
    }

    @Test("harmonic oscillator agrees with DVR on the Langer potential", arguments: [0, 1, 2, 3, 4, 5])
    func harmonicAgainstDVR(v: Int) throws {
        let state = DiatomicState(v: v, J: 0.0, reducedMass: reducedMass, energy: 0.0)

        let (wkb, _) = try wkbSolve(
            diatomicState: state,
            potentialFn: harmonicPotential,
            rBounds: (0.3, 10.0)
        )

        let dvr = try dvrEnergy(
            v: v,
            potential: { harmonicPotential($0) + langerCentrifugal($0) },
            rMin: 0.2,
            rMax: 2.6,
            pointCount: 400
        )

        // the tolerance documents the default 50-node quadrature accuracy on
        // this potential (worst case ~1.3e-6 Hartree at v = 5)
        #expect(abs(wkb.energy - dvr) < 5.0e-6)
    }

    // rotating states: the WKB solver quantizes on Morse + (J+1/2)^2 Langer
    // centrifugal; the DVR receives the same effective potential through its
    // grid (its own J(J+1) term vanishes at J = 0)
    @Test("rotating Morse levels agree with DVR on the Langer potential", arguments: [1.0, 5.0, 10.0])
    func rotatingMorseAgainstDVR(J: Double) throws {
        let state = DiatomicState(v: 0, J: J, reducedMass: reducedMass, energy: 0.0)

        let (wkb, turningPoints) = try wkbSolve(
            diatomicState: state,
            potentialFn: morsePotential,
            rBounds: morseBounds
        )

        let dvr = try dvrEnergy(
            v: 0,
            potential: {
                morsePotential($0) + centrifugalLanger(J: J, mu: reducedMass, r: $0)
            },
            rMin: 0.25 * AtomicUnits.angstromToBohr,
            rMax: 6.0 * AtomicUnits.angstromToBohr,
            pointCount: 800
        )

        // Morse + Langer centrifugal is no longer a pure Morse potential, so
        // WKB carries a genuine second-order (O(hbar^4), Dunham Y_00) shift
        // against the exact DVR spectrum (~2.3e-6 Hartree at J = 5); the
        // 50-node quadrature itself is converged to < 1e-12 Hartree
        #expect(abs(wkb.energy - dvr) < 2.0e-5)
        #expect(turningPoints.rIn < turningPoints.rOut)
        #expect(wkb.energy < 0.0)
    }

    @Test("near-dissociation level v = 16 is bound")
    func nearDissociationBound() throws {
        let state = DiatomicState(v: 16, J: 0.0, reducedMass: reducedMass, energy: 0.0)

        let (result, turningPoints) = try wkbSolve(
            diatomicState: state,
            potentialFn: morsePotential,
            rBounds: morseBounds
        )

        // the H2 Morse well holds exactly 17 bound levels (v = 0...16); the
        // last one sits just below the dissociation asymptote
        #expect(result.energy < 0.0)
        #expect(result.energy > -1.0e-3)
        #expect(turningPoints.rIn < turningPoints.rOut)
        #expect(turningPoints.rOut < morseBounds.1)
    }

    @Test("unbound level v = 17 throws wkbRootNotFound")
    func nearDissociationUnbound() {
        let state = DiatomicState(v: 17, J: 0.0, reducedMass: reducedMass, energy: 0.0)

        do {
            _ = try wkbSolve(
                diatomicState: state,
                potentialFn: morsePotential,
                rBounds: morseBounds
            )
            Issue.record("expected wkbRootNotFound for the unbound level v = 17")
        } catch let error as LEPSQCTError {
            guard case .wkbRootNotFound = error else {
                Issue.record("expected wkbRootNotFound, got \(error)")
                return
            }
        } catch {
            Issue.record("unexpected error: \(error)")
        }
    }
}

@Suite("Vibrational sampling")
struct VibrationalSamplingTests {

    private let masses = [1.008, 1.008, 1.008]

    private func makeSampler(v: Int = 0, J: Double = 0.0) throws -> (
        InitialStateSampler, DiatomicState, WKBState
    ) {
        let sampler = InitialStateSampler()
        try sampler.prepare(
            v: v,
            J: J,
            diatomicPotential: morsePotential,
            masses: masses
        )

        let bcReducedMass = masses[1] * masses[2] / (masses[1] + masses[2])
            * AtomicUnits.amuToAu

        let (quantized, turningPoints) = try wkbSolve(
            diatomicState: DiatomicState(
                v: v,
                J: J,
                reducedMass: bcReducedMass,
                energy: 0.0
            ),
            potentialFn: morsePotential,
            rBounds: morseBounds
        )

        return (sampler, quantized, turningPoints)
    }

    @Test(
        "sampled internal points lie on the Langer WKB energy shell",
        arguments: [0, 8, 16]
    )
    func internalEnergyConservation(v: Int) throws {
        let (sampler, quantized, turningPoints) = try makeSampler(v: v)

        // the published inspection state must match the independent solve
        #expect(sampler.quantizedState?.energy == quantized.energy)
        #expect(sampler.wkbState?.rIn == turningPoints.rIn)
        #expect(sampler.wkbState?.rOut == turningPoints.rOut)

        var rng = SplitMix64(seed: 0x1234_5678)
        var maxDeviation = 0.0
        var minR = Double.greatestFiniteMagnitude
        var maxR = -Double.greatestFiniteMagnitude

        for _ in 0..<2000 {
            let point = try sampler.sampleInternal(using: &rng)

            minR = min(minR, point.r)
            maxR = max(maxR, point.r)

            let total = point.p * point.p / (2.0 * reducedMass)
                + morsePotential(point.r)
                + centrifugalLanger(J: 0.0, mu: reducedMass, r: point.r)

            maxDeviation = max(maxDeviation, abs(total - quantized.energy))
        }

        #expect(maxDeviation < 1.0e-5)
        #expect(minR >= turningPoints.rIn)
        #expect(maxR <= turningPoints.rOut)
    }

    @Test("sampled BC pair sits on the Langer shell with the exact 3D embedding offset")
    func sampledInitialState() throws {
        let (sampler, quantized, _) = try makeSampler()

        let totalMass = masses.reduce(0.0, +)
        let muCollision = masses[0] * (masses[1] + masses[2]) / totalMass

        // momenta are amu * Angstrom / fs; 1 amu * Angstrom^2 / fs^2 = 1e4 kJ/mol
        var maxShellDeviation = 0.0  // Hartree
        var maxOffsetDeviation = 0.0  // Hartree
        var maxCollisionDeviation: Float = 0.0  // kJ/mol
        var maxMomentum: Float = 0.0  // amu * Angstrom / fs
        var maxComPosition: Float = 0.0  // Angstrom

        var rng = SplitMix64(seed: 0xABCD_1234)

        for _ in 0..<200 {
            let (positions, momenta) = try sampler.sample(
                collisionEnergy: 60.0,
                impactParameter: 0.0,
                initialSeparation: 10.0,
                using: &rng
            )

            maxMomentum = max(
                maxMomentum,
                simd_length(momenta[0] + momenta[1] + momenta[2])
            )

            let comPosition =
                (positions[0] * Float(masses[0]) + positions[1] * Float(masses[1])
                    + positions[2] * Float(masses[2])) / Float(totalMass)
            maxComPosition = max(maxComPosition, simd_length(comPosition))

            let vA = momenta[0] / Float(masses[0])
            let vBC = (momenta[1] + momenta[2]) / Float(masses[1] + masses[2])
            let collisionEnergy =
                0.5 * Float(muCollision) * simd_distance(vA, vBC)
                * simd_distance(vA, vBC) * 1.0e4  // kJ/mol
            maxCollisionDeviation = max(
                maxCollisionDeviation, abs(collisionEnergy - 60.0)
            )

            // BC internal energy in the BC center-of-mass frame. The sampler
            // quantizes on the Langer effective potential, but the 3D
            // embedding carries no centrifugal term at J = 0, so the true
            // embedded energy E_3D must sit below E_WKB by exactly the
            // Langer term 1 / (8 mu r^2) at the sampled separation
            let kinetic =
                (simd_length_squared(momenta[1] - Float(masses[1]) * vBC)
                    / (2.0 * Float(masses[1]))
                    + simd_length_squared(momenta[2] - Float(masses[2]) * vBC)
                        / (2.0 * Float(masses[2]))) * 1.0e4  // kJ/mol

            let rBC = Double(simd_distance(positions[1], positions[2]))
            let rAU = rBC * AtomicUnits.angstromToBohr

            let embeddedEnergy = Double(kinetic) * AtomicUnits.kJPerMolToHartree
                + morsePotential(rAU)  // Hartree, bare potential
            let langerOffset = langerCentrifugal(rAU)

            maxShellDeviation = max(
                maxShellDeviation,
                abs(embeddedEnergy + langerOffset - quantized.energy)
            )
            maxOffsetDeviation = max(
                maxOffsetDeviation,
                abs((quantized.energy - embeddedEnergy) - langerOffset)
            )
        }

        #expect(maxShellDeviation < 1.0e-5)
        #expect(maxOffsetDeviation < 1.0e-5)
        #expect(maxCollisionDeviation < 1.0e-3)
        #expect(maxMomentum < 1.0e-6)
        #expect(maxComPosition < 1.0e-5)
    }

    @Test("seeded sampling is fully deterministic")
    func seededDeterminism() throws {
        let (sampler, _, _) = try makeSampler()

        var rngA = SplitMix64(seed: 42)
        var rngB = SplitMix64(seed: 42)

        for _ in 0..<50 {
            let a = try sampler.sample(
                collisionEnergy: 60.0,
                impactParameter: 1.0,
                initialSeparation: 10.0,
                using: &rngA
            )
            let b = try sampler.sample(
                collisionEnergy: 60.0,
                impactParameter: 1.0,
                initialSeparation: 10.0,
                using: &rngB
            )

            #expect(a.positions == b.positions)
            #expect(a.momenta == b.momenta)
        }
    }

    @Test("J = 5 sampling carries the rigid-rotor angular momentum and isotropic normals")
    func rotationalSampling() throws {
        let J = 5.0
        let (sampler, _, _) = try makeSampler(v: 0, J: J)

        // expected |L_BC| in amu * Angstrom^2 / fs, the units of the sampled
        // phase space; the 3D embedding uses sqrt(J(J+1)), not Langer
        let expectedL = sqrt(J * (J + 1.0)) * AtomicUnits.auToAmu
            * AtomicUnits.bohrToAngstrom * AtomicUnits.bohrToAngstrom
            / AtomicUnits.auToFs

        var rng = SplitMix64(seed: 0x05EED_0005)
        let sampleCount = 4000

        var maxLDeviation = 0.0
        var meanNormal = simd_double3.zero
        var meanSquare = simd_double3.zero
        var meanFourth = simd_double3.zero

        for _ in 0..<sampleCount {
            let (positions, momenta) = try sampler.sample(
                collisionEnergy: 60.0,
                impactParameter: 0.0,
                initialSeparation: 10.0,
                using: &rng
            )

            let rBC = simd_double3(positions[1]) - simd_double3(positions[2])
            // relative momentum of the BC pair, invariant under the COM boost
            let pRel = (masses[2] * simd_double3(momenta[1])
                - masses[1] * simd_double3(momenta[2])) / (masses[1] + masses[2])

            let angularMomentum = simd_cross(rBC, pRel)
            let magnitude = simd_length(angularMomentum)

            maxLDeviation = max(maxLDeviation, abs(magnitude - expectedL))

            // L_BC points along the rotation-plane normal by construction
            let normal = angularMomentum / magnitude
            meanNormal += normal
            meanSquare += normal * normal
            let squared = normal * normal
            meanFourth += squared * squared
        }

        meanNormal /= Double(sampleCount)
        meanSquare /= Double(sampleCount)
        meanFourth /= Double(sampleCount)

        #expect(maxLDeviation < 2.0e-6)

        // isotropic normals: zero mean, <n_i^2> = 1/3, <n_i^4> = 1/5; the
        // fourth moment catches the 2x diagonal bias of cube-rejection
        // rotation-plane sampling, which leaves the second moment at 1/3
        for i in 0..<3 {
            #expect(abs(meanNormal[i]) < 0.03)
            #expect(abs(meanSquare[i] - 1.0 / 3.0) < 0.02)
            #expect(abs(meanFourth[i] - 1.0 / 5.0) < 0.02)
        }
    }
}

@Suite("Shared core helpers")
struct SharedHelperTests {

    private let parameters = LEPSParameters(
        De: 457.7,  // kJ/mol
        alpha: 1.942,  // Angstrom^-1
        r_e: 0.741,  // Angstrom
        delta: (1.0 - 0.106) / (1.0 + 0.106)
    )

    @Test("SplitMix64 is deterministic and seed-dependent")
    func splitMixDeterminism() {
        var a = SplitMix64(seed: 42)
        var b = SplitMix64(seed: 42)
        var c = SplitMix64(seed: 43)

        var streamsDiffer = false

        for _ in 0..<1000 {
            let x = a.next()
            #expect(x == b.next())
            if x != c.next() {
                streamsDiffer = true
            }
        }

        #expect(streamsDiffer)
    }

    @Test("SplitMix64 matches the reference stream for seed 0")
    func splitMixReference() {
        var rng = SplitMix64(seed: 0)
        #expect(rng.next() == 0xE220_A839_7B1D_CDAF)
    }

    @Test("morsePotentialHartree reproduces the well depth and asymptote")
    func morsePotentialHelper() {
        let reBohr = Double(parameters.r_e) * AtomicUnits.angstromToBohr
        let deHartree = Double(parameters.De) * AtomicUnits.kJPerMolToHartree

        #expect(
            abs(morsePotentialHartree(rBohr: reBohr, parameters: parameters)
                + deHartree) < 1.0e-12
        )
        #expect(
            abs(morsePotentialHartree(rBohr: 30.0, parameters: parameters)) < 1.0e-12
        )

        // consistent with the kJ/mol helper under the unit conversion
        let rBohr = 1.5
        #expect(
            abs(morsePotentialHartree(rBohr: rBohr, parameters: parameters)
                - morsePotentialKJPerMol(
                    r: rBohr * AtomicUnits.bohrToAngstrom,
                    parameters: parameters
                ) * AtomicUnits.kJPerMolToHartree) < 1.0e-15
        )
    }

    @Test(
        "morseEigenenergyHartree matches the Double-precision closed form",
        arguments: [0, 1, 7, 15]
    )
    func morseEigenenergyHelper(v: Int) {
        let energy = morseEigenenergyHartree(
            v: v,
            reducedMassAu: reducedMass,
            parameters: parameters
        )

        // the independent oracle uses Double literals; rounding the
        // parameters through Float shifts the spectrum by ~1e-8 Hartree
        #expect(abs(energy - morseEigenenergy(v)) < 1.0e-7)
        #expect(energy < 0.0)
    }

    @Test(
        "morseTurningPointsBohr invert the bare Morse potential",
        arguments: [0, 8, 15]
    )
    func morseTurningPointsHelper(v: Int) throws {
        let energy = morseEigenenergyHartree(
            v: v,
            reducedMassAu: reducedMass,
            parameters: parameters
        )
        let turningPoints = try #require(
            morseTurningPointsBohr(energyHartree: energy, parameters: parameters)
        )

        let reBohr = Double(parameters.r_e) * AtomicUnits.angstromToBohr
        #expect(turningPoints.rIn < reBohr)
        #expect(reBohr < turningPoints.rOut)
        #expect(
            abs(morsePotentialHartree(rBohr: turningPoints.rIn, parameters: parameters)
                - energy) < 1.0e-10
        )
        #expect(
            abs(morsePotentialHartree(rBohr: turningPoints.rOut, parameters: parameters)
                - energy) < 1.0e-10
        )
    }

    @Test("morseTurningPointsBohr returns nil outside the bound range (-De, 0)")
    func morseTurningPointsUnbound() {
        let deHartree = Double(parameters.De) * AtomicUnits.kJPerMolToHartree

        #expect(
            morseTurningPointsBohr(energyHartree: -deHartree, parameters: parameters) == nil
        )
        #expect(
            morseTurningPointsBohr(energyHartree: -2.0 * deHartree, parameters: parameters) == nil
        )
        #expect(
            morseTurningPointsBohr(energyHartree: 0.0, parameters: parameters) == nil
        )
        #expect(
            morseTurningPointsBohr(energyHartree: 0.1, parameters: parameters) == nil
        )
    }

    @Test("makeDVRGrid builds uniform interior points")
    func dvrGridHelper() throws {
        let grid = try makeDVRGrid(rMin: 0.5, rMax: 3.0, interiorCount: 4)

        // dr = 2.5 / 5 = 0.5; the Dirichlet boundaries sit on 0.5 and 3.0
        #expect(grid == [1.0, 1.5, 2.0, 2.5])
    }

    @Test("makeDVRGrid rejects invalid counts and bounds")
    func dvrGridValidation() {
        #expect(throws: LEPSQCTError.self) {
            try makeDVRGrid(rMin: 0.5, rMax: 3.0, interiorCount: 1)
        }
        #expect(throws: LEPSQCTError.self) {
            try makeDVRGrid(rMin: 0.5, rMax: 3.0, interiorCount: 0)
        }
        #expect(throws: LEPSQCTError.self) {
            try makeDVRGrid(rMin: 3.0, rMax: 0.5, interiorCount: 10)
        }
        #expect(throws: LEPSQCTError.self) {
            try makeDVRGrid(rMin: 1.0, rMax: 1.0, interiorCount: 10)
        }
        #expect(throws: LEPSQCTError.self) {
            try makeDVRGrid(rMin: .nan, rMax: 3.0, interiorCount: 10)
        }
        #expect(throws: LEPSQCTError.self) {
            try makeDVRGrid(rMin: 0.5, rMax: .infinity, interiorCount: 10)
        }
    }
}
