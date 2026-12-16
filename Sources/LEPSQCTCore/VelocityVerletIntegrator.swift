import Metal
import simd

public class VelocityVerletIntegrator {
    // the GPU kernel is hardwired to three atoms
    public static let supportedAtomCount = 3

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let integrationPipeline: MTLComputePipelineState

    // prepared state
    private var positionBuffer: MTLBuffer?
    private var momentaBuffer: MTLBuffer?
    private var massBuffer: MTLBuffer?
    private var trajectoryCount: Int = 0
    private var atomCount: Int = 0

    public init(kernelName: String, device: MTLDevice? = nil) throws {
        guard let _device = device ?? MTLCreateSystemDefaultDevice() else {
            throw LEPSQCTError.metalDeviceUnavailable
        }

        self.device = _device

        guard let _commandQueue = _device.makeCommandQueue() else {
            throw LEPSQCTError.commandQueueCreationFailed
        }

        self.commandQueue = _commandQueue

        guard let library = try? MetalLibraryLoader.load(_device) else {
            throw LEPSQCTError.metalLibraryNotFound
        }

        guard
            let integrationFunction = library.makeFunction(
                name: kernelName
            )
        else {
            throw LEPSQCTError.metalFunctionNotFound(kernelName)
        }

        do {
            self.integrationPipeline = try _device.makeComputePipelineState(
                function: integrationFunction
            )
        } catch {
            throw LEPSQCTError.pipelineCreationFailed("\(error)")
        }
    }

    public func prepare(
        positions: [simd_float3],
        momenta: [simd_float3],
        masses: [Float]
    ) throws {
        guard masses.count == Self.supportedAtomCount else {
            throw LEPSQCTError.invalidAtomCount(
                expected: Self.supportedAtomCount,
                actual: masses.count
            )
        }

        guard masses.allSatisfy({ $0.isFinite && $0 > 0.0 }) else {
            throw LEPSQCTError.invalidParameter(
                "every mass must be finite and greater than zero"
            )
        }

        guard positions.count == momenta.count else {
            throw LEPSQCTError.mismatchedBufferCounts(
                positionsCount: positions.count,
                momentaCount: momenta.count
            )
        }

        guard
            positions.count > 0,
            positions.count % Self.supportedAtomCount == 0
        else {
            throw LEPSQCTError.invalidConfigurationCount(
                positionsCount: positions.count,
                atomCount: Self.supportedAtomCount
            )
        }

        let trajectoryCount = positions.count / Self.supportedAtomCount

        guard
            let positionBuffer = device.makeBuffer(
                bytes: positions,
                length: MemoryLayout<simd_float3>.stride * positions.count,
                options: .storageModeShared
            )
        else {
            throw LEPSQCTError.bufferAllocationFailed("positions")
        }

        guard
            let momentaBuffer = device.makeBuffer(
                bytes: momenta,
                length: MemoryLayout<simd_float3>.stride * momenta.count,
                options: .storageModeShared
            )
        else {
            throw LEPSQCTError.bufferAllocationFailed("momenta")
        }

        guard
            let massBuffer = device.makeBuffer(
                bytes: masses,
                length: MemoryLayout<Float>.stride * masses.count,
                options: .storageModeShared
            )
        else {
            throw LEPSQCTError.bufferAllocationFailed("masses")
        }

        // publish the prepared state only after every allocation succeeded
        self.positionBuffer = positionBuffer
        self.momentaBuffer = momentaBuffer
        self.massBuffer = massBuffer
        self.trajectoryCount = trajectoryCount
        self.atomCount = masses.count
    }

    public func dispatch(
        parameters: LEPSParameters,
        timeStep: Float,
        totalSteps: UInt32
    ) throws {
        guard let positionBuffer, let momentaBuffer, let massBuffer,
            trajectoryCount > 0
        else {
            throw LEPSQCTError.notPrepared("VelocityVerletIntegrator")
        }

        guard timeStep.isFinite, timeStep > 0.0 else {
            throw LEPSQCTError.invalidParameter(
                "timeStep must be finite and greater than zero"
            )
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw LEPSQCTError.commandBufferCreationFailed
        }

        guard let commandEncoder = commandBuffer.makeComputeCommandEncoder()
        else {
            throw LEPSQCTError.commandEncoderCreationFailed
        }

        commandEncoder.setComputePipelineState(integrationPipeline)

        commandEncoder.setBuffer(positionBuffer, offset: 0, index: 0)
        commandEncoder.setBuffer(momentaBuffer, offset: 0, index: 1)

        var params = parameters
        commandEncoder.setBytes(
            &params,
            length: MemoryLayout<LEPSParameters>.stride,
            index: 2
        )

        commandEncoder.setBuffer(massBuffer, offset: 0, index: 3)

        var ts = timeStep
        commandEncoder.setBytes(
            &ts,
            length: MemoryLayout<Float>.stride,
            index: 4
        )

        var steps = totalSteps
        commandEncoder.setBytes(
            &steps,
            length: MemoryLayout<UInt32>.stride,
            index: 5
        )

        var count = UInt32(trajectoryCount)
        commandEncoder.setBytes(
            &count,
            length: MemoryLayout<UInt32>.stride,
            index: 6
        )

        let gridSize = MTLSize(width: trajectoryCount, height: 1, depth: 1)

        let threadgroupWidth = min(
            integrationPipeline.threadExecutionWidth,
            trajectoryCount
        )

        let threadgroupSize = MTLSize(
            width: threadgroupWidth,
            height: 1,
            depth: 1
        )

        commandEncoder.dispatchThreads(
            gridSize,
            threadsPerThreadgroup: threadgroupSize
        )
        commandEncoder.endEncoding()

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    public func finalize() throws -> (
        positions: [simd_float3], momenta: [simd_float3]
    ) {
        guard let positionBuffer, let momentaBuffer, trajectoryCount > 0 else {
            throw LEPSQCTError.notPrepared("VelocityVerletIntegrator")
        }

        let count = trajectoryCount * atomCount

        let positionPointer = positionBuffer.contents().assumingMemoryBound(
            to: simd_float3.self
        )

        let positions = Array(
            UnsafeBufferPointer(start: positionPointer, count: count)
        )

        let momentaPointer = momentaBuffer.contents().assumingMemoryBound(
            to: simd_float3.self
        )

        let momenta = Array(
            UnsafeBufferPointer(start: momentaPointer, count: count)
        )

        return (positions, momenta)
    }
}
