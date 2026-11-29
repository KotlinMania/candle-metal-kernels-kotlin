import Testing
import CandleMetalKernels

@Suite("CandleMetalKernels Swift Export Tests")
struct CandleMetalKernelsExportTests {
    @Test("DType byte widths match Rust upstream")
    func dtypeByteSizes() {
        #expect(CandleMetalKernels.DType.U8.sizeInBytes() == 1)
        #expect(CandleMetalKernels.DType.F16.sizeInBytes() == 2)
        #expect(CandleMetalKernels.DType.BF16.sizeInBytes() == 2)
        #expect(CandleMetalKernels.DType.U32.sizeInBytes() == 4)
        #expect(CandleMetalKernels.DType.F32.sizeInBytes() == 4)
        #expect(CandleMetalKernels.DType.I64.sizeInBytes() == 8)
    }

    @Test("Tile sizing, block dimensions, and MLX GEMM heuristics")
    func tileAndBlockHeuristics() {
        #expect(CandleMetalKernels.getTileSize(dtypeSize: 1) == 8)
        #expect(CandleMetalKernels.getTileSize(dtypeSize: 2) == 4)
        #expect(CandleMetalKernels.getTileSize(dtypeSize: 4) == 2)
        #expect(CandleMetalKernels.getTileSize(dtypeSize: 8) == 1)

        let dims = CandleMetalKernels.getBlockDims(dim0: 16, dim1: 16, dim2: 1)
        #expect(dims.width == 16)
        #expect(dims.height == 16)
        #expect(dims.depth == 1)

        let tile = CandleMetalKernels.kernels.selectTileConfig(
            dtype: .F32,
            m: 8,
            n: 32,
            k: 32,
            batchSize: 1,
            aTrans: false,
            bTrans: false,
            deviceType: .BasePro
        )
        #expect(tile.bm == 32)
        #expect(tile.bn == 32)
        #expect(tile.bk == 16)

        #expect(CandleMetalKernels.kernels.shouldUseSplitK(b: 1, m: 32, n: 32, k: 256))
        #expect(!CandleMetalKernels.kernels.shouldUseSplitK(b: 2, m: 32, n: 32, k: 256))
    }

    @Test("MetalKernelError variants preserve diagnostic formatting and backtrace chaining")
    func errorDiagnosticsAndBacktrace() {
        let invalid = CandleMetalKernels.MetalKernelError.InvalidInput(error: "bad stride")
        #expect(invalid.message == "Invalid input: bad stride")
        #expect(invalid.bt().message == "Invalid input: bad stride")

        let unsupported = CandleMetalKernels.MetalKernelError.UnsupportedDTypeForOp(
            dtype: "Q8_1",
            op: "qmatmul"
        )
        #expect(unsupported.message == "Unsupported dtype Q8_1 for operation qmatmul")

        let wrapped = CandleMetalKernels.MetalKernelError.WithBacktrace(
            inner: invalid,
            backtrace: "frame#0"
        )
        #expect(wrapped.message == "Invalid input: bad stride\nframe#0")
        #expect(wrapped.cause?.message == "Invalid input: bad stride")

        let lockErr = CandleMetalKernels.MetalKernelError.Companion.shared.from(message: "poisoned")
        #expect(lockErr.message == "Could not lock resource: poisoned")
    }

    @Test("Apple Metal GPU executes fill, affine, and arg_sort kernels end-to-end from Swift 6")
    func endToEndMetalGpuExecution() throws {
        guard let device = CandleMetalKernels.metal.Device.Companion.shared.systemDefault() else {
            Issue.record("Expected system default Metal device on macOS arm64")
            return
        }
        #expect(!device.architectureName().isEmpty)
        #expect(device.recommendedMaxWorkingSetSize() > 0)

        let queue = device.newCommandQueue()
        let residency = CandleMetalKernels.metal.ResidencySet.Companion.shared.new(device: device)
        let commands = CandleMetalKernels.metal.Commands.Companion.shared.new(
            commandQueue: queue,
            residencySet: residency
        )
        let kernels = CandleMetalKernels.Kernels.Companion.shared.new()
        let options = CandleMetalKernels.RESOURCE_OPTIONS

        let count: Int64 = 8
        let inputBuf = device.newBuffer(length: count * 4, options: options)
        let outputBuf = device.newBuffer(length: count * 4, options: options)
        let sortIndicesBuf = device.newBuffer(length: count * 4, options: options)

        let encoder = commands.commandEncoder()
        CandleMetalKernels.kernels.callConstFill(
            device: device,
            ep: encoder,
            kernels: kernels,
            name: "fill_f32",
            length: count,
            output: inputBuf,
            v: Float(3.0)
        )
        CandleMetalKernels.kernels.callAffine(
            device: device,
            ep: encoder,
            kernels: kernels,
            name: "affine_f32",
            dtypeSize: 4,
            size: count,
            input: CandleMetalKernels.BufferOffset.Companion.shared.zeroOffset(buffer: inputBuf),
            output: outputBuf,
            mul: Float(2.0),
            add: Float(1.5)
        )
        commands.waitUntilCompleted()

        for idx in 0 ..< count {
            #expect(outputBuf.readFloat32(byteOffset: idx * 4) == Float(7.5))
        }

        // Write descending values [8, 7, ..., 1] and run GPU arg_sort ascending
        for idx in 0 ..< count {
            inputBuf.writeFloat32(byteOffset: idx * 4, value: Float(count - idx))
        }
        let sortEncoder = commands.commandEncoder()
        CandleMetalKernels.kernels.callMlxArgSort(
            device: device,
            ep: sortEncoder,
            kernels: kernels,
            dtype: .F32,
            nrows: 1,
            ncols: count,
            src: CandleMetalKernels.BufferOffset.Companion.shared.zeroOffset(buffer: inputBuf),
            dst: sortIndicesBuf
        )
        commands.waitUntilCompleted()

        for idx in 0 ..< count {
            #expect(sortIndicesBuf.readUInt32(byteOffset: idx * 4) == UInt32(count - 1 - idx))
        }
    }
}
