import Charts
import LEPSQCTCore
import SwiftUI
import simd

// GPU opacity / b_max convergence figure:
//   left  - opacity function P(b): reaction probability at fixed impact
//           parameters, with the reactive cutoff b_cut marked for reference
//   right - integral cross section sigma(E) versus b_max for disk-uniform
//           sampling, with binomial +/- 1 sigma error bars and the converged
//           plateau band; under-cutoff disks (b_max < b_cut) miss reactive
//           flux and sit below the plateau
//
// Every point is a real GPU ensemble (InitialStateSampler ->
// VelocityVerletIntegrator -> classifyTrajectory -> estimateCrossSection) on
// the shared H + H2 LEPS surface (morseParameters in DVRWKBComparison.swift).

private let bmaxMasses = [1.008, 1.008, 1.008]
private let bmaxCollisionEnergy = 60.0  // kJ/mol
private let bmaxTimeStep: Float = 0.1  // fs
private let bmaxTotalSteps: UInt32 = 10_000
private let bmaxSeed: UInt64 = 42
private let bmaxSeparation = 10.0  // Angstrom
private let bCut = 1.0  // Angstrom, reactive cutoff reference

private let opacityColor = Color(red: 0.93, green: 0.33, blue: 0.31)
private let underCutoffColor = Color(red: 0.95, green: 0.60, blue: 0.20)
private let convergedColor = Color(red: 0.30, green: 0.45, blue: 0.85)

struct OpacityPoint: Identifiable {
    let id: Int
    let b: Double  // Angstrom
    let probability: Double
}

struct CrossSectionPoint: Identifiable {
    let id: Int
    let bMax: Double  // Angstrom
    let crossSection: Double  // Angstrom^2
    let standardError: Double  // Angstrom^2
    let converged: Bool
}

// One impact-parameter ensemble: a distribution and its trajectory count.
private struct EnsembleSpec {
    let distribution: ImpactParameterDistribution
    let count: Int
}

private struct EnsembleResult {
    let reactiveCount: Int
    let validCount: Int
}

// Sample, propagate, and classify every ensemble. All trajectories across the
// specs are packed into a single batch so each panel costs one GPU dispatch;
// per-trajectory SplitMix64 streams derived from (seed, globalIndex) keep the
// ensembles reproducible.
private func runEnsembles(_ specs: [EnsembleSpec]) throws -> [EnsembleResult] {
    let sampler = InitialStateSampler()
    try sampler.prepare(
        v: 0,
        J: 0.0,
        diatomicPotential: { morsePotentialHartree(rBohr: $0, parameters: morseParameters) },
        masses: bmaxMasses
    )

    let totalTrajectories = specs.reduce(0) { $0 + $1.count }
    var positions = [simd_float3](repeating: .zero, count: totalTrajectories * 3)
    var momenta = [simd_float3](repeating: .zero, count: totalTrajectories * 3)

    var globalIndex = 0
    for spec in specs {
        for _ in 0..<spec.count {
            var seeder = SplitMix64(seed: bmaxSeed ^ UInt64(globalIndex))
            var rng = SplitMix64(seed: seeder.next())

            let b = try sampleImpactParameter(spec.distribution, using: &rng)
            let (initialPositions, initialMomenta) = try sampler.sample(
                collisionEnergy: bmaxCollisionEnergy,
                impactParameter: b,
                initialSeparation: bmaxSeparation,
                using: &rng
            )

            let offset = globalIndex * 3
            for i in 0..<3 {
                positions[offset + i] = initialPositions[i]
                momenta[offset + i] = initialMomenta[i]
            }
            globalIndex += 1
        }
    }

    let integrator = try VelocityVerletIntegrator(kernelName: "velocity_verlet_leps_kernel")
    try integrator.prepare(
        positions: positions,
        momenta: momenta,
        masses: bmaxMasses.map { Float($0) }
    )
    try integrator.dispatch(
        parameters: morseParameters,
        timeStep: bmaxTimeStep,
        totalSteps: bmaxTotalSteps
    )
    let (finalPositions, finalMomenta) = try integrator.finalize()

    var results: [EnsembleResult] = []
    var base = 0
    for spec in specs {
        var reactiveCount = 0
        var validCount = 0

        for t in 0..<spec.count {
            let offset = (base + t) * 3
            let channel = try classifyTrajectory(
                positions: Array(finalPositions[offset..<(offset + 3)]),
                momenta: Array(finalMomenta[offset..<(offset + 3)]),
                masses: bmaxMasses,
                parameters: morseParameters
            )

            switch channel {
            case .reactiveAB, .reactiveAC:
                reactiveCount += 1
                validCount += 1
            case .nonReactiveBC, .dissociation:
                validCount += 1
            case .unresolvedComplex:
                break
            }
        }

        results.append(EnsembleResult(reactiveCount: reactiveCount, validCount: validCount))
        base += spec.count
    }

    return results
}

struct OpacityChart: View {
    let data: [OpacityPoint]

    var body: some View {
        Chart {
            ForEach(data) { point in
                AreaMark(
                    x: .value("Impact parameter", point.b),
                    y: .value("P(b)", point.probability)
                )
                .foregroundStyle(opacityColor.opacity(0.15))
                .interpolationMethod(.linear)

                LineMark(
                    x: .value("Impact parameter", point.b),
                    y: .value("P(b)", point.probability)
                )
                .foregroundStyle(opacityColor)
                .lineStyle(StrokeStyle(lineWidth: 1.8))
                .interpolationMethod(.linear)

                PointMark(
                    x: .value("Impact parameter", point.b),
                    y: .value("P(b)", point.probability)
                )
                .foregroundStyle(opacityColor)
                .symbolSize(55)
            }

            RuleMark(x: .value("b_cut", bCut))
                .foregroundStyle(Color(white: 0.45))
                .lineStyle(StrokeStyle(lineWidth: 1.2, dash: [5, 4]))
                .annotation(position: .top, alignment: .center) {
                    Text("b_cut = 1.0 Å")
                        .font(.caption)
                        .foregroundStyle(Color(white: 0.35))
                }
        }
        .chartXScale(domain: 0.0...1.6)
        .chartYScale(domain: 0.0...0.25)
        .chartXAxis {
            AxisMarks(values: .stride(by: 0.2))
        }
        .chartYAxis {
            AxisMarks(values: .stride(by: 0.05))
        }
        .chartXAxisLabel("Impact parameter b (Å)")
        .chartYAxisLabel("Reaction probability P(b)", position: .trailing, alignment: .center)
    }
}

struct CrossSectionChart: View {
    let data: [CrossSectionPoint]
    let plateauMean: Double
    let bandHalf: Double

    private let underSeries = "Under cutoff (b_max < b_cut)"
    private let convergedSeries = "Converged (b_max ≥ b_cut)"

    private var yMax: Double {
        let top = data.map { $0.crossSection + $0.standardError }.max() ?? 1.0
        return max(top, plateauMean + bandHalf) * 1.15
    }

    var body: some View {
        Chart {
            // converged plateau band across the full b_max range
            RectangleMark(
                xStart: .value("b_max", 0.7),
                xEnd: .value("b_max", 2.1),
                yStart: .value("sigma", plateauMean - bandHalf),
                yEnd: .value("sigma", plateauMean + bandHalf)
            )
            .foregroundStyle(convergedColor.opacity(0.12))

            ForEach(data) { point in
                RuleMark(
                    x: .value("b_max", point.bMax),
                    yStart: .value("sigma", point.crossSection - point.standardError),
                    yEnd: .value("sigma", point.crossSection + point.standardError)
                )
                .foregroundStyle(point.converged ? convergedColor : underCutoffColor)
                .lineStyle(StrokeStyle(lineWidth: 1.2))

                PointMark(
                    x: .value("b_max", point.bMax),
                    y: .value("sigma", point.crossSection)
                )
                .foregroundStyle(
                    by: .value("Series", point.converged ? convergedSeries : underSeries)
                )
                .symbolSize(90)
            }
        }
        .chartXScale(domain: 0.7...2.1)
        .chartYScale(domain: 0.0...yMax)
        .chartXAxis {
            AxisMarks(values: .stride(by: 0.2))
        }
        .chartXAxisLabel("b_max (Å)")
        .chartYAxisLabel("Cross section σ (Å²)", position: .trailing, alignment: .center)
        .chartLegend(position: .top, alignment: .leading)
        .chartForegroundStyleScale(
            domain: [underSeries, convergedSeries],
            range: [underCutoffColor, convergedColor]
        )
    }
}

// Runs the GPU ensembles and composes the two-panel figure. The white
// background and explicit frames match the other PlotTool figures so the 2x
// ImageRenderer produces a clean PNG without fixed-dimension fallbacks.
func makeBMaxFigure() throws -> some View {
    // left panel: opacity function P(b) at fixed impact parameters
    let opacityB: [Double] = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.94, 0.98, 1.0, 1.2, 1.5]
    let opacityResults = try runEnsembles(
        opacityB.map { EnsembleSpec(distribution: .fixed($0), count: 20_000) }
    )
    let opacityPoints = opacityB.enumerated().map { (i, b) in
        let result = opacityResults[i]
        let probability = result.validCount > 0
            ? Double(result.reactiveCount) / Double(result.validCount)
            : 0.0
        return OpacityPoint(id: i, b: b, probability: probability)
    }

    // right panel: cross section sigma(E) versus b_max, disk-uniform sampling
    let bMaxValues: [Double] = [0.8, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0]
    let bMaxResults = try runEnsembles(
        bMaxValues.map { EnsembleSpec(distribution: .diskUniform(bMax: $0), count: 40_000) }
    )
    let crossSectionPoints = try bMaxValues.enumerated().map { (i, bMax) in
        let estimate = try estimateCrossSection(
            reactiveCount: bMaxResults[i].reactiveCount,
            validCount: bMaxResults[i].validCount,
            bMax: bMax
        )
        return CrossSectionPoint(
            id: i,
            bMax: bMax,
            crossSection: estimate.crossSection,
            standardError: estimate.standardError,
            converged: bMax >= bCut
        )
    }

    // converged plateau: mean and statistical scatter of the b_max >= b_cut points
    let convergedValues = crossSectionPoints.filter { $0.converged }.map { $0.crossSection }
    let plateauMean = convergedValues.reduce(0.0, +) / Double(convergedValues.count)
    let plateauVariance = convergedValues
        .map { ($0 - plateauMean) * ($0 - plateauMean) }
        .reduce(0.0, +) / Double(convergedValues.count)
    let bandHalf = max(sqrt(plateauVariance), 0.01 * plateauMean)

    return HStack(alignment: .center, spacing: 18.0) {
        VStack(alignment: .leading, spacing: 4.0) {
            Text("Opacity function P(b)")
                .font(.headline)
            OpacityChart(data: opacityPoints)
                .frame(width: 560, height: 520)
        }

        VStack(alignment: .leading, spacing: 4.0) {
            Text("Cross section convergence")
                .font(.headline)
            CrossSectionChart(
                data: crossSectionPoints,
                plateauMean: plateauMean,
                bandHalf: bandHalf
            )
            .frame(width: 560, height: 520)
        }
    }
    .padding(20.0)
    .background(Color.white)
}