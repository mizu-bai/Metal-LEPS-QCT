import Charts
import LEPSQCTCore
import SwiftUI

// DVR vs WKB comparison figure:
//   left  - Morse potential with the DVR quantum probability density |psi|^2
//           and the WKB classical density P(r) ~ 1/|v(r)| for v = 0 and v = 8
//   right - three deviations versus v on a log scale: the physical Langer
//           shift, the WKB solver error (against a DVR run on the same
//           Langer effective potential), and the DVR grid error

private let kcalPerHartree = AtomicUnits.HartreeToKJPerMol / 4.184
private let cmPerKJ = 83.593

private let morseDeHa = 457.7 * AtomicUnits.kJPerMolToHartree
private let morseAlphaBohr = 1.942 * AtomicUnits.bohrToAngstrom
private let morseReBohr = 0.741 * AtomicUnits.angstromToBohr
private let comparisonMass = 0.504 * AtomicUnits.amuToAu

private func morseV(_ rBohr: Double) -> Double {
    let e = exp(-morseAlphaBohr * (rBohr - morseReBohr))
    return morseDeHa * (e * e - 2.0 * e)
}

// bare Morse bound spectrum
private func closedFormEnergy(_ v: Int) -> Double {
    let lambda = sqrt(2.0 * comparisonMass * morseDeHa) / morseAlphaBohr
    return -(morseAlphaBohr * morseAlphaBohr / (2.0 * comparisonMass))
        * pow(lambda - Double(v) - 0.5, 2.0)
}

// energy above the well minimum, kcal/mol
private func wellKcal(_ energyHartree: Double) -> Double {
    (energyHartree + morseDeHa) * kcalPerHartree
}

private let dvrGridLo = 0.25 * AtomicUnits.angstromToBohr
private let dvrGridHi = 6.0 * AtomicUnits.angstromToBohr
private let dvrPointCount = 800

private func dvrGrid() -> [Double] {
    let dr = (dvrGridHi - dvrGridLo) / Double(dvrPointCount - 1)
    return (0..<dvrPointCount).map { dvrGridLo + Double($0) * dr }
}

private func dvrSolveAll() throws -> DVRState {
    let rGrid = dvrGrid()
    let state = DiatomicState(v: 0, J: 0.0, reducedMass: comparisonMass, energy: 0.0)
    let (_, dvrState) = try dvrSolve(
        diatomicState: state,
        rGrid: rGrid,
        vGrid: rGrid.map(morseV)
    )
    return dvrState
}

private func wkbLevel(v: Int) throws -> (DiatomicState, WKBState) {
    try wkbSolve(
        diatomicState: DiatomicState(v: v, J: 0.0, reducedMass: comparisonMass, energy: 0.0),
        potentialFn: morseV,
        rBounds: (0.3 * AtomicUnits.angstromToBohr, 10.0 * AtomicUnits.angstromToBohr)
    )
}

struct DensityPoint: Identifiable {
    let id: Int
    let r: Double  // Angstrom
    let y: Double  // kcal/mol
    let series: String
}

struct DeviationPoint: Identifiable {
    let id: String
    let v: Int
    let y: Double  // log10 |dE| in cm^-1
    let series: String
}

private enum ComparisonData {

    static let densityLegend =
        ["V(r)", "DVR |ψ|² v=0", "DVR |ψ|² v=8", "WKB P(r) v=0", "WKB P(r) v=8"]

    static let deviationLegend =
        [
            "Langer shift (WKB − theory)",
            "WKB error (WKB − DVR on Langer)",
            "DVR grid error (DVR − theory)",
        ]

    // potential curve plus quantum/classical densities for v = 0 and v = 8
    // static figure data cannot propagate errors; a solver failure here is a
    // programming error in the validation tool, so trap with try!
    static let density: [DensityPoint] = {
        let dvr = try! dvrSolveAll()
        let level0 = try! wkbLevel(v: 0)
        let level8 = try! wkbLevel(v: 8)

        var points: [DensityPoint] = []

        // potential curve
        for i in 0...460 {
            let rAngstrom = 0.30 + 2.3 * Double(i) / 460.0
            let vWell = wellKcal(morseV(rAngstrom * AtomicUnits.angstromToBohr))
            points.append(DensityPoint(id: points.count, r: rAngstrom, y: vWell, series: "V(r)"))
        }

        // density height scale: v = 0 quantum peak maps to 8 kcal
        var maxPsi2 = 0.0
        for v in [0, 8] {
            for i in 0..<dvrPointCount {
                let psi2 = dvr.wavefunctions[i * dvrPointCount + v]
                    * dvr.wavefunctions[i * dvrPointCount + v]
                if v == 0 {
                    maxPsi2 = max(maxPsi2, psi2)
                }
            }
        }
        let scale = 8.0 / maxPsi2

        // DVR |psi|^2 at the level energies
        for v in [0, 8] {
            let series = "DVR |ψ|² v=\(v)"
            let level = wellKcal(dvr.energies[v])

            for i in 0..<dvrPointCount {
                let rAngstrom = dvr.rGrid[i] * AtomicUnits.bohrToAngstrom
                if rAngstrom < 0.30 || rAngstrom > 2.60 {
                    continue
                }

                let psi = dvr.wavefunctions[i * dvrPointCount + v]
                points.append(
                    DensityPoint(
                        id: points.count, r: rAngstrom,
                        y: level + min(psi * psi * scale, 10.0),
                        series: series
                    )
                )
            }
        }

        // WKB classical density P(r) ~ 1/sqrt(E - V_Langer), normalized
        for (v, level) in [(0, level0), (8, level8)] {
            let series = "WKB P(r) v=\(v)"
            let energy = level.0.energy
            let rIn = level.1.rIn
            let rOut = level.1.rOut

            let steps = 1200
            var density = [Double](repeating: 0.0, count: steps + 1)
            var integral = 0.0

            for i in 0...steps {
                let r = rIn + Double(i) / Double(steps) * (rOut - rIn)
                let kinetic =
                    energy - morseV(r)
                    - centrifugalLanger(J: 0.0, mu: comparisonMass, r: r)
                density[i] = kinetic > 0.0 ? 1.0 / sqrt(kinetic) : 0.0

                if i > 0 {
                    integral += 0.5 * (density[i - 1] + density[i]) * ((rOut - rIn) / Double(steps))
                }
            }

            for i in 0...steps {
                let rAngstrom = (rIn + Double(i) / Double(steps) * (rOut - rIn))
                    * AtomicUnits.bohrToAngstrom
                if rAngstrom < 0.30 || rAngstrom > 2.60 {
                    continue
                }

                let height = min(density[i] / integral * scale, 11.5)
                points.append(
                    DensityPoint(
                        id: points.count, r: rAngstrom,
                        y: wellKcal(energy) + height,
                        series: series
                    )
                )
            }
        }

        return points
    }()

    // three deviations versus v on a log scale, cm^-1
    static let deviations: [DeviationPoint] = {
        let rGrid = dvrGrid()

        func dvrEnergy(_ potential: (Double) -> Double, v: Int) throws -> Double {
            let state = DiatomicState(v: v, J: 0.0, reducedMass: comparisonMass, energy: 0.0)
            let (result, _) = try dvrSolve(
                diatomicState: state,
                rGrid: rGrid,
                vGrid: rGrid.map(potential)
            )
            return result.energy
        }

        var points: [DeviationPoint] = []

        for v in 0...15 {
            let closed = closedFormEnergy(v)
            let wkb = try! wkbLevel(v: v).0.energy
            let dvrLanger = try! dvrEnergy(
                { morseV($0) + centrifugalLanger(J: 0.0, mu: comparisonMass, r: $0) },
                v: v
            )
            let dvrBare = try! dvrEnergy(morseV, v: v)

            let shift = abs(wkb - closed) * AtomicUnits.HartreeToKJPerMol * cmPerKJ
            let wkbError = abs(wkb - dvrLanger) * AtomicUnits.HartreeToKJPerMol * cmPerKJ
            let dvrError = abs(dvrBare - closed) * AtomicUnits.HartreeToKJPerMol * cmPerKJ

            points.append(
                DeviationPoint(
                    id: "shift-\(v)", v: v,
                    y: log10(max(shift, 1.0e-8)),
                    series: ComparisonData.deviationLegend[0]
                )
            )
            points.append(
                DeviationPoint(
                    id: "wkb-\(v)", v: v,
                    y: log10(max(wkbError, 1.0e-8)),
                    series: ComparisonData.deviationLegend[1]
                )
            )
            points.append(
                DeviationPoint(
                    id: "dvr-\(v)", v: v,
                    y: log10(max(dvrError, 1.0e-8)),
                    series: ComparisonData.deviationLegend[2]
                )
            )
        }

        return points
    }()
}

struct DensityChart: View {
    let data: [DensityPoint]

    var body: some View {
        Chart {
            ForEach(data) { point in
                if point.series.hasPrefix("WKB") {
                    LineMark(
                        x: .value("Bond length", point.r),
                        y: .value("Energy", point.y)
                    )
                    .foregroundStyle(by: .value("Series", point.series))
                    .lineStyle(StrokeStyle(lineWidth: 1.8, dash: [5, 4]))
                } else if point.series == "V(r)" {
                    LineMark(
                        x: .value("Bond length", point.r),
                        y: .value("Energy", point.y)
                    )
                    .foregroundStyle(by: .value("Series", point.series))
                    .lineStyle(StrokeStyle(lineWidth: 1.5))
                } else {
                    LineMark(
                        x: .value("Bond length", point.r),
                        y: .value("Energy", point.y)
                    )
                    .foregroundStyle(by: .value("Series", point.series))
                    .lineStyle(StrokeStyle(lineWidth: 1.2))
                }
            }
        }
        .chartXScale(domain: 0.30...2.60)
        .chartYScale(domain: 0...105)
        .chartXAxis {
            AxisMarks(values: .stride(by: 0.25))
        }
        .chartYAxis {
            AxisMarks(values: .stride(by: 20))
        }
        .chartXAxisLabel("Bond length (Å)")
        .chartYAxisLabel("Energy above well (kcal/mol)", position: .trailing, alignment: .center)
        .chartLegend(position: .top, alignment: .leading)
        .chartForegroundStyleScale(
            domain: ComparisonData.densityLegend,
            range: [
                Color(white: 0.45),
                Color(red: 0.93, green: 0.33, blue: 0.31),
                Color(red: 0.93, green: 0.62, blue: 0.60),
                Color(red: 0.30, green: 0.45, blue: 0.85),
                Color(red: 0.60, green: 0.72, blue: 0.92),
            ]
        )
    }
}

struct DeviationChart: View {
    let data: [DeviationPoint]

    var body: some View {
        Chart {
            ForEach(data) { point in
                PointMark(
                    x: .value("v", point.v),
                    y: .value("log10 |dE|", point.y)
                )
                .foregroundStyle(by: .value("Series", point.series))
                .symbolSize(140)
            }
        }
        .chartXScale(domain: -0.5...15.5)
        .chartYScale(domain: -5...2.5)
        .chartXAxis {
            AxisMarks(values: .stride(by: 2))
        }
        .chartYAxis {
            AxisMarks(values: .stride(by: 1))
        }
        .chartXAxisLabel("vibrational quantum number v")
        .chartYAxisLabel("log₁₀ |ΔE| (cm⁻¹)", position: .trailing, alignment: .center)
        .chartLegend(position: .top, alignment: .leading)
        .chartForegroundStyleScale(
            domain: ComparisonData.deviationLegend,
            range: [
                Color(red: 0.30, green: 0.45, blue: 0.85),
                Color(red: 0.95, green: 0.60, blue: 0.20),
                Color(white: 0.45),
            ]
        )
    }
}

@ViewBuilder
func makeComparisonFigure() -> some View {
    HStack(alignment: .center, spacing: 18.0) {
        DensityChart(data: ComparisonData.density)
            .frame(width: 580, height: 560)

        DeviationChart(data: ComparisonData.deviations)
            .frame(width: 580, height: 560)
    }
    .padding(20.0)
    .background(Color.white)
}

// renders a SwiftUI view to PNG at 2x scale in the working directory
@MainActor
func renderFigure(_ view: some View, to name: String) {
    let renderer = ImageRenderer(content: view)
    renderer.scale = 2.0
    renderer.isOpaque = true

    guard let image = renderer.nsImage else {
        fatalError("ImageRenderer produced no image")
    }

    guard let tiff = image.tiffRepresentation,
        let rep = NSBitmapImageRep(data: tiff),
        let png = rep.representation(using: .png, properties: [:])
    else {
        fatalError("PNG encoding failed")
    }

    let outputURL = URL(
        fileURLWithPath: FileManager.default.currentDirectoryPath
    ).appendingPathComponent(name)

    do {
        try png.write(to: outputURL)
        print("wrote \(outputURL.path)")
    } catch {
        fatalError("could not write \(outputURL.path): \(error)")
    }
}
