// port-lint: source metal/encoder.rs
package io.github.kotlinmania.candlemetalkernels.metal

import io.github.kotlinmania.candlemetalkernels.EncoderProvider
import io.github.kotlinmania.candlemetalkernels.MetalKernelError
import io.github.kotlinmania.candlemetalkernels.kernels.AttnMaskParams
import io.github.kotlinmania.candlemetalkernels.kernels.AttnParams
import io.github.kotlinmania.candlemetalkernels.kernels.GemmParams
import io.github.kotlinmania.half.BF16
import io.github.kotlinmania.half.F16
import io.github.kotlinmania.rustlang.core.F16 as RustF16

data class MTLSize(
    val width: Long,
    val height: Long,
    val depth: Long,
)

internal typealias PrevCeOutputs = MutableMap<Long, Fence>

internal class EncoderState {
    var prevOutputs: MutableSet<Long> = mutableSetOf()
    var nextOutputs: MutableSet<Long> = mutableSetOf()
    var prevInputs: MutableSet<Long> = mutableSetOf()
    var nextInputs: MutableSet<Long> = mutableSetOf()
    var needsBarrier: Boolean = false
    val allInputs: MutableSet<Long> = mutableSetOf()
    val allOutputs: MutableSet<Long> = mutableSetOf()

    companion object {
        fun new(): EncoderState = EncoderState()
    }
}

class DebugGroupGuard internal constructor(
    private val encoder: ComputeCommandEncoder,
) {
    private var popped: Boolean = false

    fun drop() {
        if (!popped) {
            popped = true
            encoder.popDebugGroupInternal()
        }
    }
}

class ComputeCommandEncoder internal constructor(
    internal val native: NativeComputeEncoderHandle,
    internal val commandBuffer: CommandBuffer,
    internal val fence: Fence,
    internal val state: EncoderState = EncoderState.new(),
    internal val stateLock: NativeMutexHandle = NativeMutexHandle(),
) : EncoderProvider {
    private var ended: Boolean = false
    private var openDebugGroups: Int = 0
    internal var currentPipeline: ComputePipeline? = null

    fun label(): String? = native.label()

    override fun encoder(): ComputeCommandEncoder = this

    fun asRef(): ComputeCommandEncoder = this

    fun setThreadgroupMemoryLength(length: Long, index: Long) {
        native.setThreadgroupMemoryLength(length, index)
    }

    fun dispatchThreads(threadsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize) {
        autoBarrier()
        native.dispatchThreads(threadsPerGrid, threadsPerThreadgroup)
    }

    fun dispatchThreadGroups(threadgroupsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize) {
        autoBarrier()
        native.dispatchThreadGroups(threadgroupsPerGrid, threadsPerThreadgroup)
    }

    private fun autoBarrier() {
        val insertBarrier =
            stateLock.withLock {
                if (state.needsBarrier) {
                    state.needsBarrier = false
                    state.prevOutputs = state.nextOutputs
                    state.nextOutputs = mutableSetOf()
                    state.prevInputs = state.nextInputs
                    state.nextInputs = mutableSetOf()
                    true
                } else {
                    state.prevOutputs.addAll(state.nextOutputs)
                    state.nextOutputs.clear()
                    state.prevInputs.addAll(state.nextInputs)
                    state.nextInputs.clear()
                    false
                }
            }
        if (insertBarrier) {
            native.insertMemoryBarrier()
        }
    }

    fun setInputBuffer(index: Long, buffer: Buffer?, offset: Long) {
        if (buffer != null) {
            val ptr = buffer.rawPtr()
            stateLock.withLock {
                if (ptr in state.prevOutputs) {
                    state.needsBarrier = true
                }
                state.nextInputs.add(ptr)
                state.allInputs.add(ptr)
            }
            commandBuffer.registerBoundBuffer(buffer)
        }
        native.setBuffer(buffer?.native, offset, index)
    }

    fun setOutputBuffer(index: Long, buffer: Buffer?, offset: Long) {
        if (buffer != null) {
            val ptr = buffer.rawPtr()
            stateLock.withLock {
                if (ptr in state.prevOutputs || ptr in state.prevInputs) {
                    state.needsBarrier = true
                }
                state.nextOutputs.add(ptr)
                state.allOutputs.add(ptr)
            }
            commandBuffer.registerBoundBuffer(buffer)
        }
        native.setBuffer(buffer?.native, offset, index)
    }

    fun setBytesDirectly(index: Long, length: Long, pointer: Any?) {
        if (pointer == null || pointer is Unit || length <= 0L) return
        val bytes = encodeHostDataToBytes(pointer)
        native.setBytes(bytes, length, index)
    }

    fun setBytes(index: Long, data: Any?) {
        if (data == null || data is Unit) return
        val bytes = encodeHostDataToBytes(data)
        if (bytes.isNotEmpty()) {
            native.setBytes(bytes, bytes.size.toLong(), index)
        }
    }

    fun setComputePipelineState(pipeline: ComputePipeline) {
        this.currentPipeline = pipeline
        native.setComputePipelineState(pipeline.native)
    }

    fun insertMemoryBarrier() {
        native.insertMemoryBarrier()
    }

    fun waitForFence(fence: Fence) {
        native.waitForFence(fence.native)
    }

    fun updateFence(fence: Fence) {
        native.updateFence(fence.native)
    }

    fun endEncoding() {
        val shouldEnd =
            stateLock.withLock {
                if (ended) {
                    false
                } else {
                    ended = true
                    true
                }
            }
        if (shouldEnd) {
            while (openDebugGroups > 0) {
                openDebugGroups -= 1
                native.popDebugGroup()
            }
            native.updateFence(fence.native)
            native.endEncoding()
        }
    }

    internal fun endEncodingWithoutExtraFenceUpdate() {
        val shouldEnd =
            stateLock.withLock {
                if (ended) {
                    false
                } else {
                    ended = true
                    true
                }
            }
        if (shouldEnd) {
            while (openDebugGroups > 0) {
                openDebugGroups -= 1
                native.popDebugGroup()
            }
            native.endEncoding()
        }
    }

    fun encodePipeline(pipeline: ComputePipeline, f: (ComputeCommandEncoder) -> Unit) {
        setComputePipelineState(pipeline)
        f(this)
    }

    fun setLabel(label: String) {
        native.setLabel(label)
    }

    fun debugGroup(label: String): DebugGroupGuard {
        stateLock.withLock {
            if (!ended) {
                openDebugGroups += 1
                native.pushDebugGroup(label)
            }
        }
        return DebugGroupGuard(this)
    }

    internal fun popDebugGroupInternal() {
        stateLock.withLock {
            if (!ended && openDebugGroups > 0) {
                openDebugGroups -= 1
                native.popDebugGroup()
            }
        }
    }

    fun drop() {
        endEncoding()
    }

    companion object {
        internal fun new(
            raw: NativeComputeEncoderHandle,
            commandBuffer: CommandBuffer,
            fence: Fence,
        ): ComputeCommandEncoder = ComputeCommandEncoder(raw, commandBuffer, fence)
    }
}

data class BufferRange(
    val start: Long,
    val length: Long,
)

class BlitCommandEncoder internal constructor(
    internal val native: NativeBlitEncoderHandle,
    internal val commandBuffer: CommandBuffer,
    internal val fence: Fence,
    internal val prevCeOutputs: PrevCeOutputs,
    internal val prevCeOutputsLock: NativeMutexHandle,
) {
    private val trackedOutputs: MutableList<Long> = mutableListOf()
    private var ended: Boolean = false

    fun label(): String? = native.label()

    fun asRef(): BlitCommandEncoder = this

    fun waitForFence(fence: Fence) {
        native.waitForFence(fence.native)
    }

    fun updateFence(fence: Fence) {
        native.updateFence(fence.native)
    }

    fun endEncoding() {
        if (ended) return
        ended = true
        updateFence(fence)
        native.endEncoding()
        prevCeOutputsLock.withLock {
            for (out in trackedOutputs) {
                prevCeOutputs[out] = fence
            }
        }
    }

    fun setLabel(label: String) {
        native.setLabel(label)
    }

    fun copyFromBuffer(
        sourceBuffer: Buffer,
        sourceOffset: Long,
        destinationBuffer: Buffer,
        destinationOffset: Long,
        size: Long,
    ) {
        val srcPtr = sourceBuffer.rawPtr()
        val fenceToWait = prevCeOutputsLock.withLock { prevCeOutputs[srcPtr] }
        if (fenceToWait != null) {
            native.waitForFence(fenceToWait.native)
        }
        trackedOutputs.add(destinationBuffer.rawPtr())
        commandBuffer.registerBoundBuffer(sourceBuffer)
        commandBuffer.registerBoundBuffer(destinationBuffer)
        native.copyFromBuffer(
            sourceBuffer.native,
            sourceOffset,
            destinationBuffer.native,
            destinationOffset,
            size,
        )
    }

    fun fillBuffer(buffer: Buffer, range: BufferRange, value: UByte) {
        val ptr = buffer.rawPtr()
        val fenceToWait = prevCeOutputsLock.withLock { prevCeOutputs[ptr] }
        if (fenceToWait != null) {
            native.waitForFence(fenceToWait.native)
        }
        trackedOutputs.add(ptr)
        commandBuffer.registerBoundBuffer(buffer)
        native.fillBuffer(buffer.native, range.start, range.length, value)
    }

    fun fillBuffer(buffer: Buffer, range: Pair<Long, Long>, value: UByte) {
        fillBuffer(buffer, BufferRange(range.first, range.second), value)
    }

    companion object {
        internal fun new(
            raw: NativeBlitEncoderHandle,
            commandBuffer: CommandBuffer,
            fence: Fence,
            prevCeOutputs: PrevCeOutputs,
            prevCeOutputsLock: NativeMutexHandle,
        ): BlitCommandEncoder =
            BlitCommandEncoder(raw, commandBuffer, fence, prevCeOutputs, prevCeOutputsLock)
    }
}

internal fun putI16Le(dst: ByteArray, offset: Int, bits: Int) {
    dst[offset] = (bits and 0xFF).toByte()
    dst[offset + 1] = ((bits ushr 8) and 0xFF).toByte()
}

internal fun putI32Le(dst: ByteArray, offset: Int, bits: Int) {
    dst[offset] = (bits and 0xFF).toByte()
    dst[offset + 1] = ((bits ushr 8) and 0xFF).toByte()
    dst[offset + 2] = ((bits ushr 16) and 0xFF).toByte()
    dst[offset + 3] = ((bits ushr 24) and 0xFF).toByte()
}

internal fun putI64Le(dst: ByteArray, offset: Int, bits: Long) {
    for (b in 0 until 8) {
        dst[offset + b] = ((bits ushr (b * 8)) and 0xFFL).toByte()
    }
}

internal fun encodeHostDataToBytes(data: Any?): ByteArray =
    when (data) {
        null, is Unit -> ByteArray(0)
        is ByteArray -> data
        is UByteArray -> data.asByteArray()
        is Boolean -> byteArrayOf(if (data) 1 else 0)
        is Byte -> byteArrayOf(data)
        is UByte -> byteArrayOf(data.toByte())
        is Short -> ByteArray(2).also { putI16Le(it, 0, data.toInt()) }
        is UShort -> ByteArray(2).also { putI16Le(it, 0, data.toInt()) }
        is F16 -> ByteArray(2).also { putI16Le(it, 0, data.toBits().toInt()) }
        is BF16 -> ByteArray(2).also { putI16Le(it, 0, data.toBits().toInt()) }
        is RustF16 -> ByteArray(2).also { putI16Le(it, 0, data.toBits().toInt()) }
        is Int -> ByteArray(4).also { putI32Le(it, 0, data) }
        is UInt -> ByteArray(4).also { putI32Le(it, 0, data.toInt()) }
        is Float -> ByteArray(4).also { putI32Le(it, 0, data.toRawBits()) }
        is Long -> ByteArray(8).also { putI64Le(it, 0, data) }
        is ULong -> ByteArray(8).also { putI64Le(it, 0, data.toLong()) }
        is Double -> ByteArray(8).also { putI64Le(it, 0, data.toRawBits()) }
        is GemmParams -> data.toBytes()
        is AttnParams -> data.toBytes()
        is AttnMaskParams -> data.toBytes()
        is ShortArray ->
            ByteArray(data.size * 2).also { out ->
                for (i in data.indices) {
                    putI16Le(out, i * 2, data[i].toInt())
                }
            }

        is UShortArray ->
            ByteArray(data.size * 2).also { out ->
                for (i in data.indices) {
                    putI16Le(out, i * 2, data[i].toInt())
                }
            }

        is IntArray ->
            ByteArray(data.size * 4).also { out ->
                for (i in data.indices) {
                    putI32Le(out, i * 4, data[i])
                }
            }

        is UIntArray ->
            ByteArray(data.size * 4).also { out ->
                for (i in data.indices) {
                    putI32Le(out, i * 4, data[i].toInt())
                }
            }

        is FloatArray ->
            ByteArray(data.size * 4).also { out ->
                for (i in data.indices) {
                    putI32Le(out, i * 4, data[i].toRawBits())
                }
            }

        is LongArray ->
            ByteArray(data.size * 8).also { out ->
                for (i in data.indices) {
                    putI64Le(out, i * 8, data[i])
                }
            }

        is ULongArray ->
            ByteArray(data.size * 8).also { out ->
                for (i in data.indices) {
                    putI64Le(out, i * 8, data[i].toLong())
                }
            }

        is DoubleArray ->
            ByteArray(data.size * 8).also { out ->
                for (i in data.indices) {
                    putI64Le(out, i * 8, data[i].toRawBits())
                }
            }

        is List<*> -> encodeListToBytes(data)
        else -> MetalKernelError.InvalidInput("Unsupported Metal constant bytes payload: ${data::class}").raise()
    }

private fun encodeListToBytes(items: List<*>): ByteArray {
    if (items.isEmpty()) {
        return ByteArray(8)
    }
    return when (items[0]) {
        is Long, is ULong, is Double ->
            ByteArray(items.size * 8).also { out ->
                for (i in items.indices) {
                    val bits =
                        when (val elem = items[i]) {
                            is Long -> elem
                            is ULong -> elem.toLong()
                            is Double -> elem.toRawBits()
                            else -> 0L
                        }
                    putI64Le(out, i * 8, bits)
                }
            }

        is Int, is UInt, is Float ->
            ByteArray(items.size * 4).also { out ->
                for (i in items.indices) {
                    val bits =
                        when (val elem = items[i]) {
                            is Int -> elem
                            is UInt -> elem.toInt()
                            is Float -> elem.toRawBits()
                            else -> 0
                        }
                    putI32Le(out, i * 4, bits)
                }
            }

        is Short, is UShort, is F16, is BF16, is RustF16 ->
            ByteArray(items.size * 2).also { out ->
                for (i in items.indices) {
                    val bits =
                        when (val elem = items[i]) {
                            is Short -> elem.toInt()
                            is UShort -> elem.toInt()
                            is F16 -> elem.toBits().toInt()
                            is BF16 -> elem.toBits().toInt()
                            is RustF16 -> elem.toBits().toInt()
                            else -> 0
                        }
                    putI16Le(out, i * 2, bits)
                }
            }

        is Byte, is UByte, is Boolean ->
            ByteArray(items.size) { i ->
                when (val elem = items[i]) {
                    is Byte -> elem
                    is UByte -> elem.toByte()
                    is Boolean -> if (elem) 1 else 0
                    else -> 0
                }
            }

        else -> MetalKernelError.InvalidInput("Unsupported Metal list element payload: ${items[0]}").raise()
    }
}
