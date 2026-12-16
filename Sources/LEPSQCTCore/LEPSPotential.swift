import Metal
import simd

public struct LEPSParameters: Equatable, Sendable {
    public var De: Float  // kJ/mol
    public var alpha: Float  // Angstrom^-1
    public var r_e: Float  // Angstrom
    public var delta: Float  // Sato parameter related value: (1.0f - S) / (1.0f + S)

    public init(De: Float, alpha: Float, r_e: Float, delta: Float) {
        self.De = De
        self.alpha = alpha
        self.r_e = r_e
        self.delta = delta
    }
}

public struct LEPSPotentialCalculator {
    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue

    private let energyPipeline: MTLComputePipelineState
    private let energyAndForcesPipeline: MTLComputePipelineState

    public let atomCount: Int
    public var parameters: LEPSParameters

    public init(parameters: LEPSParameters, device: MTLDevice? = nil) throws {
        // constant
        self.atomCount = 3

        // store parameters
        self.parameters = parameters

        // create device
        guard let _device = device ?? MTLCreateSystemDefaultDevice() else {
            throw LEPSQCTError.metalDeviceUnavailable
        }

        self.device = _device

        // make command queue
        guard let _commandQueue = _device.makeCommandQueue() else {
            throw LEPSQCTError.commandQueueCreationFailed
        }

        self.commandQueue = _commandQueue

        // load metal library
        guard let library = try? MetalLibraryLoader.load(_device) else {
            throw LEPSQCTError.metalLibraryNotFound
        }

        // find kernel functions
        guard
            let energyFunction = library.makeFunction(
                name: "leps_energy_kernel"
            )
        else {
            throw LEPSQCTError.metalFunctionNotFound("leps_energy_kernel")
        }

        guard
            let energyAndForcesFunction = library.makeFunction(
                name: "leps_energy_and_forces_kernel"
            )
        else {
            throw LEPSQCTError.metalFunctionNotFound(
                "leps_energy_and_forces_kernel"
            )
        }

        do {
            self.energyPipeline = try _device.makeComputePipelineState(
                function: energyFunction
            )
        } catch {
            throw LEPSQCTError.pipelineCreationFailed("\(error)")
        }

        do {
            self.energyAndForcesPipeline = try _device.makeComputePipelineState(
                function: energyAndForcesFunction
            )
        } catch {
            throw LEPSQCTError.pipelineCreationFailed("\(error)")
        }
    }

    public func calculateEnergy(_ positions: [simd_float3]) throws -> [Float] {
        if positions.isEmpty {
            return [Float]()
        }

        guard positions.count % atomCount == 0 else {
            throw LEPSQCTError.invalidConfigurationCount(
                positionsCount: positions.count,
                atomCount: atomCount
            )
        }

        let configurationCount = UInt32(positions.count / atomCount)

        var energies = [Float](repeating: 0, count: Int(configurationCount))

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
            let energyBuffer = device.makeBuffer(
                bytes: &energies,
                length: MemoryLayout<Float>.stride * energies.count,
                options: .storageModeShared
            )
        else {
            throw LEPSQCTError.bufferAllocationFailed("energies")
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw LEPSQCTError.commandBufferCreationFailed
        }

        guard let commandEncoder = commandBuffer.makeComputeCommandEncoder()
        else {
            throw LEPSQCTError.commandEncoderCreationFailed
        }

        commandEncoder.setComputePipelineState(energyPipeline)

        commandEncoder.setBuffer(positionBuffer, offset: 0, index: 0)
        commandEncoder.setBuffer(energyBuffer, offset: 0, index: 1)

        var _parameters = self.parameters
        commandEncoder.setBytes(
            &_parameters,
            length: MemoryLayout<LEPSParameters>.stride,
            index: 2
        )

        var _configurationCount = configurationCount
        commandEncoder.setBytes(
            &_configurationCount,
            length: MemoryLayout<UInt32>.stride,
            index: 3
        )

        let gridSize = MTLSize(
            width: Int(configurationCount),
            height: 1,
            depth: 1
        )

        let threadgroupWidth = min(
            energyPipeline.threadExecutionWidth,
            Int(configurationCount)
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

        let energyPointer = energyBuffer.contents().assumingMemoryBound(
            to: Float.self
        )

        energies = Array(
            UnsafeBufferPointer(
                start: energyPointer,
                count: energies.count
            )
        )

        return energies
    }

    public func calculateEnergyAndForces(_ positions: [simd_float3]) throws -> (
        energies: [Float], forces: [simd_float3]
    ) {
        if positions.isEmpty {
            return ([Float](), [simd_float3]())
        }

        guard positions.count % atomCount == 0 else {
            throw LEPSQCTError.invalidConfigurationCount(
                positionsCount: positions.count,
                atomCount: atomCount
            )
        }

        let configurationCount = UInt32(positions.count / atomCount)

        var energies = [Float](repeating: 0, count: Int(configurationCount))
        var forces = [simd_float3](
            repeating: .zero,
            count: Int(configurationCount * 3)
        )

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
            let energyBuffer = device.makeBuffer(
                bytes: &energies,
                length: MemoryLayout<Float>.stride * energies.count,
                options: .storageModeShared
            )
        else {
            throw LEPSQCTError.bufferAllocationFailed("energies")
        }

        guard
            let forceBuffer = device.makeBuffer(
                bytes: &forces,
                length: MemoryLayout<simd_float3>.stride * forces.count,
                options: .storageModeShared
            )
        else {
            throw LEPSQCTError.bufferAllocationFailed("forces")
        }

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw LEPSQCTError.commandBufferCreationFailed
        }

        guard let commandEncoder = commandBuffer.makeComputeCommandEncoder()
        else {
            throw LEPSQCTError.commandEncoderCreationFailed
        }

        commandEncoder.setComputePipelineState(energyAndForcesPipeline)

        commandEncoder.setBuffer(positionBuffer, offset: 0, index: 0)
        commandEncoder.setBuffer(energyBuffer, offset: 0, index: 1)
        commandEncoder.setBuffer(forceBuffer, offset: 0, index: 2)

        var params = self.parameters

        commandEncoder.setBytes(
            &params,
            length: MemoryLayout<LEPSParameters>.stride,
            index: 3
        )

        var count = configurationCount

        commandEncoder.setBytes(
            &count,
            length: MemoryLayout<UInt32>.stride,
            index: 4
        )

        let gridSize = MTLSize(
            width: Int(configurationCount),
            height: 1,
            depth: 1
        )

        let threadgroupWidth = min(
            energyAndForcesPipeline.threadExecutionWidth,
            Int(configurationCount)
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

        let energyPointer = energyBuffer.contents().assumingMemoryBound(
            to: Float.self
        )

        energies = Array(
            UnsafeBufferPointer(start: energyPointer, count: energies.count)
        )

        let forcePointer = forceBuffer.contents().assumingMemoryBound(
            to: simd_float3.self
        )

        forces = Array(
            UnsafeBufferPointer(start: forcePointer, count: forces.count)
        )

        return (energies, forces)
    }
}
