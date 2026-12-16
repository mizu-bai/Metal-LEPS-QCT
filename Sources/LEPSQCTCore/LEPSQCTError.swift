import Foundation

// Typed errors surfaced by the public LEPSQCTCore API. Every failure mode of
// the Metal setup, the host/kernel contracts and the numerical solvers is
// represented here so callers can handle them instead of trapping.
public enum LEPSQCTError: Error, LocalizedError, Equatable, Sendable {
    // Metal setup and runtime
    case metalDeviceUnavailable
    case commandQueueCreationFailed
    case metalLibraryNotFound
    case metalFunctionNotFound(String)
    case pipelineCreationFailed(String)
    case bufferAllocationFailed(String)
    case commandBufferCreationFailed
    case commandEncoderCreationFailed

    // input and contract validation
    case invalidAtomCount(expected: Int, actual: Int)
    case invalidConfigurationCount(positionsCount: Int, atomCount: Int)
    case mismatchedBufferCounts(positionsCount: Int, momentaCount: Int)
    case invalidParameter(String)

    // state ordering
    case notPrepared(String)

    // numerical solvers
    case dvrDiagonalizationFailed(info: Int32)
    case wkbRootNotFound(v: Int, J: Double, eMin: Double, eMax: Double)
    case wkbTurningPointsNotBracketed(energy: Double)

    public var errorDescription: String? {
        switch self {
        case .metalDeviceUnavailable:
            return "No Metal device is available on this system."
        case .commandQueueCreationFailed:
            return "Failed to create a Metal command queue."
        case .metalLibraryNotFound:
            return "No compiled Metal library could be loaded from the module bundle."
        case .metalFunctionNotFound(let name):
            return "Metal function '\(name)' was not found in the library."
        case .pipelineCreationFailed(let details):
            return "Failed to create a Metal compute pipeline state: \(details)"
        case .bufferAllocationFailed(let name):
            return "Failed to allocate the Metal buffer '\(name)'."
        case .commandBufferCreationFailed:
            return "Failed to create a Metal command buffer."
        case .commandEncoderCreationFailed:
            return "Failed to create a Metal compute command encoder."

        case .invalidAtomCount(let expected, let actual):
            return "Expected \(expected) atoms but received \(actual)."
        case .invalidConfigurationCount(let positionsCount, let atomCount):
            return
                "Position count \(positionsCount) is not a positive multiple of the atom count \(atomCount)."
        case .mismatchedBufferCounts(let positionsCount, let momentaCount):
            return
                "Positions count \(positionsCount) does not match momenta count \(momentaCount)."
        case .invalidParameter(let details):
            return "Invalid parameter: \(details)"

        case .notPrepared(let component):
            return "\(component) is not prepared; call prepare(...) successfully first."

        case .dvrDiagonalizationFailed(let info):
            return "DVR diagonalization failed (LAPACK dsyev info = \(info))."
        case .wkbRootNotFound(let v, let J, let eMin, let eMax):
            return
                "WKB root not found for v=\(v), J=\(J) with search bounds "
                + "E_min=\(eMin) Hartree, E_max=\(eMax) Hartree; "
                + "check that rBounds brackets the turning points."
        case .wkbTurningPointsNotBracketed(let energy):
            return
                "WKB turning points are not bracketed at the optimal energy "
                + "\(energy) Hartree."
        }
    }
}
