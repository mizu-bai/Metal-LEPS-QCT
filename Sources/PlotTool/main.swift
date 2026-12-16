import AppKit
import Charts
import LEPSQCTCore
import SwiftUI

// Renders the quasiclassical validation figure:
//   left  - Morse potential with the WKB-quantized vibrational levels
//   right - bond-length histograms of sampled internal states for v = 0 and
//           v = 8, overlaid with the microcanonical theory P(r) ~ 1/|v(r)|
//
// Usage: swift run PlotTool [output.png]

// H2 Morse parameters, atomic units
private let morseDe = 457.7 * AtomicUnits.kJPerMolToHartree
private let morseAlpha = 1.942 * AtomicUnits.bohrToAngstrom
private let morseRe = 0.741 * AtomicUnits.angstromToBohr
private let reducedMass = 0.504 * AtomicUnits.amuToAu
private let bounds = (
    0.3 * AtomicUnits.angstromToBohr, 10.0 * AtomicUnits.angstromToBohr
)

private let kcalPerKJ = 1.0 / 4.184

// small deterministic SplitMix64 generator for reproducible sampling
private struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

private func morsePotential(_ rBohr: Double) -> Double {
    let e = exp(-morseAlpha * (rBohr - morseRe))
    return morseDe * (e * e - 2.0 * e)
}

// energy above the well minimum, kcal/mol
private func wellEnergy(_ energyHartree: Double) -> Double {
    (energyHartree + morseDe) * AtomicUnits.HartreeToKJPerMol * kcalPerKJ
}

// closed-form Morse bound spectrum and turning points (bare potential)
private func morseTheoryLevels(v: Int) -> (energy: Double, rIn: Double, rOut: Double) {
    let lambda = sqrt(2.0 * reducedMass * morseDe) / morseAlpha
    let energy =
        -(morseAlpha * morseAlpha / (2.0 * reducedMass))
        * pow(lambda - Double(v) - 0.5, 2.0)
    let s = sqrt(1.0 + energy / morseDe)
    return (
        energy,
        morseRe - log(1.0 + s) / morseAlpha,
        morseRe - log(1.0 - s) / morseAlpha
    )
}

struct CurvePoint: Identifiable {
    let id: Int
    let r: Double
    let e: Double
}

struct LevelSegment: Identifiable {
    let id: String
    let rIn: Double
    let rOut: Double
    let e: Double
}

struct Bin: Identifiable {
    let id: Int
    let rLo: Double
    let rHi: Double
    let count: Int
}

struct TheoryPoint: Identifiable {
    let id: Int
    let r: Double
    let count: Double
}

private let qctColor = Color(red: 0.93, green: 0.33, blue: 0.31)
private let theoryLevelColor = Color(red: 0.70, green: 0.82, blue: 0.95)

private var potentialCurve: [CurvePoint] {
    var points: [CurvePoint] = []

    for i in 0...370 {
        let rAngstrom = 0.35 + 1.85 * Double(i) / 370.0
        let energy = wellEnergy(morsePotential(rAngstrom * AtomicUnits.angstromToBohr))
        points.append(CurvePoint(id: i, r: rAngstrom, e: energy))
    }

    return points
}

private func quantizedLevel(v: Int) throws -> LevelSegment {
    let state = DiatomicState(v: v, J: 0.0, reducedMass: reducedMass, energy: 0.0)
    let (result, turningPoints) = try wkbSolve(
        diatomicState: state,
        potentialFn: morsePotential,
        rBounds: bounds
    )

    return LevelSegment(
        id: "qct-\(v)",
        rIn: turningPoints.rIn * AtomicUnits.bohrToAngstrom,
        rOut: turningPoints.rOut * AtomicUnits.bohrToAngstrom,
        e: wellEnergy(result.energy)
    )
}

private func theoryLevel(v: Int) -> LevelSegment {
    let level = morseTheoryLevels(v: v)

    return LevelSegment(
        id: "theory-\(v)",
        rIn: level.rIn * AtomicUnits.bohrToAngstrom,
        rOut: level.rOut * AtomicUnits.bohrToAngstrom,
        e: wellEnergy(level.energy)
    )
}

// bond-length histogram of sampled internal (r, p) points with the
// microcanonical theory curve P(r) ~ 1 / sqrt(E - V_eff(r)), normalized to
// the sample count
private func bondLengthDistribution(v: Int) throws -> ([Bin], [TheoryPoint]) {
    let sampler = InitialStateSampler()
    try sampler.prepare(
        v: v,
        J: 0.0,
        diatomicPotential: morsePotential,
        masses: [1.008, 1.008, 1.008]
    )

    let state = DiatomicState(v: v, J: 0.0, reducedMass: reducedMass, energy: 0.0)
    let (quantized, turningPoints) = try wkbSolve(
        diatomicState: state,
        potentialFn: morsePotential,
        rBounds: bounds
    )

    let lo = turningPoints.rIn
    let hi = turningPoints.rOut
    let binCount = 30
    let binWidth = (hi - lo) / Double(binCount)

    var counts = [Int](repeating: 0, count: binCount)

    // deterministic SplitMix64 stream so the figure is reproducible
    var rng = SplitMix64(seed: 0x5EED_2026)
    let sampleCount = 20_000

    for _ in 0..<sampleCount {
        let point = try sampler.sampleInternal(using: &rng)
        let bin = min(binCount - 1, max(0, Int((point.r - lo) / binWidth)))
        counts[bin] += 1
    }

    // normalize the classical density over (lo, hi) by trapezoid quadrature
    let steps = 2000
    var density = [Double](repeating: 0.0, count: steps + 1)
    var integral = 0.0

    for i in 0...steps {
        let r = lo + Double(i) / Double(steps) * (hi - lo)
        let kinetic =
            quantized.energy - morsePotential(r)
            - centrifugalLanger(J: 0.0, mu: reducedMass, r: r)
        density[i] = kinetic > 0.0 ? 1.0 / sqrt(kinetic) : 0.0

        if i > 0 {
            integral += 0.5 * (density[i - 1] + density[i]) * ((hi - lo) / Double(steps))
        }
    }

    var bins: [Bin] = []
    var theory: [TheoryPoint] = []

    for b in 0..<binCount {
        let rLo = lo + Double(b) * binWidth
        let rHi = rLo + binWidth
        let rMid = 0.5 * (rLo + rHi)

        bins.append(
            Bin(
                id: b,
                rLo: rLo * AtomicUnits.bohrToAngstrom,
                rHi: rHi * AtomicUnits.bohrToAngstrom,
                count: counts[b]
            )
        )

        let kinetic =
            quantized.energy - morsePotential(rMid)
            - centrifugalLanger(J: 0.0, mu: reducedMass, r: rMid)
        let predicted =
            kinetic > 0.0
            ? Double(sampleCount) * binWidth / sqrt(kinetic) / integral
            : 0.0

        theory.append(TheoryPoint(id: b, r: rMid * AtomicUnits.bohrToAngstrom, count: predicted))
    }

    return (bins, theory)
}

// quantized levels are computed up front so the chart builders stay non-throwing
let qctLevels = try (0...8).map { try quantizedLevel(v: $0) }

struct PotentialChart: View {
    var body: some View {
        Chart {
            potentialMarks
            levelMarks
        }
        .chartXScale(domain: 0.35...2.2)
        .chartYScale(domain: 0...85)
        .chartXAxis {
            AxisMarks(values: .stride(by: 0.2))
        }
        .chartYAxis {
            AxisMarks(values: .stride(by: 10))
        }
        .chartXAxisLabel("Bond length (Å)")
        .chartYAxisLabel("Energy (kcal/mol)", position: .trailing, alignment: .center)
        .chartLegend(position: .top, alignment: .leading)
        .chartForegroundStyleScale(
            domain: ["Morse theory", "QCT (WKB + Langer)"],
            range: [theoryLevelColor, qctColor]
        )
    }

    @ChartContentBuilder
    private var potentialMarks: some ChartContent {
        ForEach(potentialCurve) { point in
            LineMark(
                x: .value("Bond length", point.r),
                y: .value("Energy", point.e)
            )
            .foregroundStyle(Color(white: 0.55))
            .lineStyle(StrokeStyle(lineWidth: 1.5))
        }
    }

    @ChartContentBuilder
    private var levelMarks: some ChartContent {
        ForEach(qctLevels) { level in
            levelMark(level, colorKey: "QCT (WKB + Langer)", width: 6.0)
        }

        ForEach(0...8, id: \.self) { v in
            levelMark(theoryLevel(v: v), colorKey: "Morse theory", width: 2.0)
        }
    }

    private func levelMark(_ level: LevelSegment, colorKey: String, width: CGFloat)
        -> some ChartContent
    {
        RuleMark(
            xStart: .value("Bond length", level.rIn),
            xEnd: .value("Bond length", level.rOut),
            y: .value("Energy", level.e)
        )
        .foregroundStyle(by: .value("Quantization", colorKey))
        .lineStyle(StrokeStyle(lineWidth: width))
    }
}

struct HistogramChart: View {
    let bins: [Bin]
    let theory: [TheoryPoint]
    let title: String
    let domain: ClosedRange<Double>

    var body: some View {
        VStack(alignment: .leading, spacing: 4.0) {
            Text(title)
                .font(.headline)

            Chart {
                histogramMarks
                theoryMarks
            }
            .chartXScale(domain: domain)
            .chartXAxisLabel("Bond length (Å)")
            .chartYAxisLabel("Frequency")
            .chartLegend(position: .top, alignment: .leading)
            .chartForegroundStyleScale(
                domain: ["QCT samples", "Theory 1/|v|"],
                range: [qctColor, Color.black]
            )
        }
    }

    @ChartContentBuilder
    private var histogramMarks: some ChartContent {
        ForEach(bins) { bin in
            BarMark(
                x: .value("Bond length", 0.5 * (bin.rLo + bin.rHi)),
                yStart: .value("Frequency", 0),
                yEnd: .value("Frequency", bin.count)
            )
            .foregroundStyle(by: .value("Series", "QCT samples"))
        }
    }

    @ChartContentBuilder
    private var theoryMarks: some ChartContent {
        ForEach(theory) { point in
            LineMark(
                x: .value("Bond length", point.r),
                y: .value("Frequency", point.count)
            )
            .foregroundStyle(by: .value("Series", "Theory 1/|v|"))
            .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [5, 4]))
        }
    }
}

let histogram0 = try bondLengthDistribution(v: 0)
let histogram8 = try bondLengthDistribution(v: 8)

// shared x domain so the two histograms are directly comparable
let histogramDomain =
    min(histogram0.0.first!.rLo, histogram8.0.first!.rLo) - 0.03
    ... max(histogram0.0.last!.rHi, histogram8.0.last!.rHi) + 0.03

let figure = HStack(alignment: .center, spacing: 18.0) {
    PotentialChart()
        .frame(width: 460, height: 540)

    VStack(spacing: 18.0) {
        HistogramChart(bins: histogram8.0, theory: histogram8.1, title: "v = 8", domain: histogramDomain)
            .frame(width: 690, height: 261)

        HistogramChart(bins: histogram0.0, theory: histogram0.1, title: "v = 0", domain: histogramDomain)
            .frame(width: 690, height: 261)
    }
}
.padding(20.0)
.background(Color.white)

let outputName = CommandLine.arguments.count > 1
    ? CommandLine.arguments[1] : "qct_validation.png"

renderFigure(figure, to: outputName)
renderFigure(makeComparisonFigure(), to: "dvr_wkb_comparison.png")
