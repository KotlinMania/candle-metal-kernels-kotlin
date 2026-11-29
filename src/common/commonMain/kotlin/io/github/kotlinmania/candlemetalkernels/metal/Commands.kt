// port-lint: source metal/commands.rs
package io.github.kotlinmania.candlemetalkernels.metal

import io.github.kotlinmania.candlemetalkernels.EncoderProvider
import io.github.kotlinmania.candlemetalkernels.MetalKernelError
import io.github.kotlinmania.rustlang.core.num.saturatingSub
import kotlin.concurrent.atomics.AtomicLong

const val DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER: Long = 50L

class CommandQueue internal constructor(
    internal val native: NativeCommandQueueHandle,
    var labelVal: String? = null,
) {
    fun setLabel(label: String?) {
        this.labelVal = label
        native.setLabel(label)
    }

    fun addResidencySet(raw: Any?) {
        when (raw) {
            is NativeResidencySetHandle -> native.addResidencySet(raw)
            is ResidencySet -> native.addResidencySet(raw.native)
        }
    }

    companion object {
        fun new(raw: Any? = null): CommandQueue =
            when (raw) {
                is CommandQueue -> raw
                is NativeCommandQueueHandle -> CommandQueue(raw)
                else -> {
                    val dev = Device.systemDefault() ?: Device.new()
                    dev.newCommandQueue()
                }
            }
    }
}

fun createCommandBuffer(commandQueue: CommandQueue): CommandBuffer =
    CommandBuffer.new(commandQueue.native.createCommandBuffer())

class CommandsGuard(
    val currentEncoder: ComputeCommandEncoder,
) : EncoderProvider {
    override fun encoder(): ComputeCommandEncoder = currentEncoder

    fun asRef(): ComputeCommandEncoder = currentEncoder

    fun setLabel(label: String) {
        asRef().setLabel(label)
    }

    fun setComputePipelineState(pipeline: ComputePipeline) {
        asRef().setComputePipelineState(pipeline)
    }

    fun debugGroup(label: String): DebugGroupGuard = asRef().debugGroup(label)
}

class BlitCommandsGuard(
    var stateVal: BlitCommandEncoder,
) {
    fun asRef(): BlitCommandEncoder = stateVal

    fun asMut(): BlitCommandEncoder = stateVal

    fun setLabel(label: String) {
        asRef().setLabel(label)
    }

    fun copyFromBuffer(
        srcBuffer: Buffer,
        srcOffset: Long,
        dstBuffer: Buffer,
        dstOffset: Long,
        size: Long,
    ) {
        asMut().copyFromBuffer(srcBuffer, srcOffset, dstBuffer, dstOffset, size)
    }

    fun fillBuffer(buffer: Buffer, range: BufferRange, value: UByte) {
        asMut().fillBuffer(buffer, range, value)
    }

    fun fillBuffer(buffer: Buffer, range: Pair<Long, Long>, value: UByte) {
        asMut().fillBuffer(buffer, range, value)
    }

    fun drop() {
        asRef().endEncoding()
    }
}

internal class EntryState(
    var current: CommandBuffer,
    val inFlight: MutableList<CommandBuffer> = mutableListOf(),
    var currentEncoder: ComputeCommandEncoder? = null,
) {
    companion object {
        fun new(cb: CommandBuffer): EntryState = EntryState(cb)
    }
}

class Commands(
    val commandQueue: CommandQueue,
    val device: Device,
    val computePerBuffer: Long = resolveComputePerBuffer(),
) {
    private val stateLock: NativeMutexHandle = NativeMutexHandle()
    private val state: EntryState = EntryState.new(createCommandBuffer(commandQueue))
    private val computeCount: AtomicLong = AtomicLong(0L)
    private val prevCeOutputsLock: NativeMutexHandle = NativeMutexHandle()
    private val prevCeOutputs: PrevCeOutputs = mutableMapOf()

    fun commandEncoder(): CommandsGuard =
        stateLock.withLock {
            val count = computeCount.fetchAndAdd(1L)
            if (count >= computePerBuffer) {
                commitSwapLocked(state, 1L)
            }
            var enc = state.currentEncoder
            if (enc == null) {
                val fence = Fence.new(device)
                val newEnc = state.current.computeCommandEncoder(fence)
                val priorFences =
                    prevCeOutputsLock.withLock {
                        val seen = HashSet<Long>()
                        val list = ArrayList<Fence>()
                        for (f in prevCeOutputs.values) {
                            if (seen.add(f.native.id)) {
                                list.add(f)
                            }
                        }
                        list
                    }
                for (f in priorFences) {
                    newEnc.waitForFence(f)
                }
                state.currentEncoder = newEnc
                enc = newEnc
            }
            CommandsGuard(enc)
        }

    fun blitCommandEncoder(): BlitCommandsGuard =
        stateLock.withLock {
            val count = computeCount.fetchAndAdd(1L)
            if (count >= computePerBuffer) {
                commitSwapLocked(state, 1L)
            }
            val enc = state.currentEncoder
            if (enc != null) {
                endEncoding(enc)
                state.currentEncoder = null
            }
            val fence = Fence.new(device)
            val blit = state.current.blitCommandEncoder(fence, prevCeOutputs, prevCeOutputsLock)
            val priorFences =
                prevCeOutputsLock.withLock {
                    val seen = HashSet<Long>()
                    val list = ArrayList<Fence>()
                    for (f in prevCeOutputs.values) {
                        if (seen.add(f.native.id)) {
                            list.add(f)
                        }
                    }
                    list
                }
            for (f in priorFences) {
                blit.waitForFence(f)
            }
            BlitCommandsGuard(blit)
        }

    fun waitUntilCompleted() {
        flushAndWait()
    }

    fun flushAndWait() {
        val toWait =
            stateLock.withLock {
                if (computeCount.load() > 0L) {
                    commitSwapLocked(state, 0L)
                }
                val snapshot = state.inFlight.toList()
                state.inFlight.clear()
                snapshot
            }
        val last = toWait.lastOrNull()
        if (last != null) {
            ensureCompleted(last)
        }
        val earlierCount = toWait.size.saturatingSub(1)
        for (i in 0 until earlierCount) {
            val cb = toWait[i]
            if (cb.status() == MTLCommandBufferStatus.Error) {
                val msg = cb.error() ?: "unknown error"
                MetalKernelError.CommandBufferError(msg).raise()
            }
            cb.syncBoundBuffersFromGpu()
        }
        prevCeOutputsLock.withLock {
            prevCeOutputs.clear()
        }
    }

    fun flushAndWaitCurrent() {
        val (cb, allToSync) =
            stateLock.withLock {
                commitSwapLocked(state, 0L)
                Pair(state.inFlight.lastOrNull(), state.inFlight.toList())
            }
        if (cb != null) {
            ensureCompleted(cb)
            for (earlier in allToSync) {
                earlier.syncBoundBuffersFromGpu()
            }
            stateLock.withLock {
                state.inFlight.removeAll { it.status() == MTLCommandBufferStatus.Completed }
            }
        }
    }

    fun flush() {
        stateLock.withLock {
            if (computeCount.load() > 0L) {
                commitSwapLocked(state, 0L)
            }
        }
    }

    private fun commitSwapLocked(state: EntryState, resetTo: Long) {
        val enc = state.currentEncoder
        if (enc != null) {
            endEncoding(enc)
            state.currentEncoder = null
        }
        when (state.current.status()) {
            MTLCommandBufferStatus.NotEnqueued, MTLCommandBufferStatus.Enqueued -> {
                state.current.commit()
            }

            else -> {}
        }
        val newCb = createCommandBuffer(commandQueue)
        val oldCb = state.current
        state.current = newCb
        state.inFlight.add(oldCb)
        computeCount.store(resetTo)
    }

    private fun ensureCompleted(cb: CommandBuffer) {
        when (cb.status()) {
            MTLCommandBufferStatus.NotEnqueued, MTLCommandBufferStatus.Enqueued -> {
                cb.commit()
                cb.waitUntilCompleted()
            }

            MTLCommandBufferStatus.Committed, MTLCommandBufferStatus.Scheduled -> {
                cb.waitUntilCompleted()
            }

            MTLCommandBufferStatus.Completed -> {
                cb.syncBoundBuffersFromGpu()
            }

            MTLCommandBufferStatus.Error -> {
                val msg = cb.error() ?: "unknown error"
                MetalKernelError.CommandBufferError(msg).raise()
            }
        }
        if (cb.status() == MTLCommandBufferStatus.Error) {
            val msg = cb.error() ?: "unknown error"
            MetalKernelError.CommandBufferError(msg).raise()
        }
    }

    private fun endEncoding(encoder: ComputeCommandEncoder) {
        val allOutputs =
            encoder.stateLock.withLock {
                encoder.state.allOutputs.toSet()
            }
        val fence = encoder.fence
        prevCeOutputsLock.withLock {
            for (output in allOutputs) {
                prevCeOutputs[output] = fence
            }
        }
        encoder.updateFence(fence)
        encoder.endEncodingWithoutExtraFenceUpdate()
    }

    fun drop() {
        flush()
    }

    companion object {
        fun new(
            commandQueue: CommandQueue,
            residencySet: ResidencySet? = null,
        ): Commands {
            if (residencySet != null) {
                val rawSet = residencySet.raw()
                if (rawSet != null) {
                    commandQueue.addResidencySet(rawSet)
                }
            }
            val device = Device(commandQueue.native.device)
            return Commands(commandQueue, device, resolveComputePerBuffer())
        }
    }
}

private fun resolveComputePerBuffer(): Long =
    platformGetEnv("CANDLE_METAL_COMPUTE_PER_BUFFER")?.toLongOrNull()
        ?: DEFAULT_CANDLE_METAL_COMPUTE_PER_BUFFER
