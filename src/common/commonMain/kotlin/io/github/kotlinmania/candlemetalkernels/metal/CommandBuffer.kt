// port-lint: source metal/command_buffer.rs
package io.github.kotlinmania.candlemetalkernels.metal

import io.github.kotlinmania.candlemetalkernels.MetalKernelError

enum class MTLCommandBufferStatus {
    NotEnqueued,
    Enqueued,
    Committed,
    Scheduled,
    Completed,
    Error,
}

class CommandBuffer internal constructor(
    internal val native: NativeCommandBufferHandle,
) {
    private val boundLock: NativeMutexHandle = NativeMutexHandle()
    private val boundBuffers: LinkedHashSet<Buffer> = LinkedHashSet()
    private var syncedAfterCompletion: Boolean = false

    fun label(): String? = native.label()

    fun asRef(): CommandBuffer = this

    fun computeCommandEncoder(fence: Fence): ComputeCommandEncoder =
        ComputeCommandEncoder.new(native.computeCommandEncoder(), this, fence)

    fun computeCommandEncoderNoFence(): ComputeCommandEncoder {
        val device = Device(native.device)
        val fence = Fence.new(device)
        return ComputeCommandEncoder.new(native.computeCommandEncoder(), this, fence)
    }

    fun blitCommandEncoder(fence: Fence): BlitCommandEncoder =
        BlitCommandEncoder.new(native.blitCommandEncoder(), this, fence, mutableMapOf(), NativeMutexHandle())

    internal fun blitCommandEncoder(
        fence: Fence,
        prevCeOutputs: PrevCeOutputs,
        prevCeOutputsLock: NativeMutexHandle,
    ): BlitCommandEncoder =
        BlitCommandEncoder.new(native.blitCommandEncoder(), this, fence, prevCeOutputs, prevCeOutputsLock)

    fun commit() {
        native.commit()
    }

    fun enqueue() {
        native.enqueue()
    }

    fun setLabel(label: String) {
        native.setLabel(label)
    }

    fun status(): MTLCommandBufferStatus = native.status()

    fun error(): String? = native.error()

    fun waitUntilCompleted() {
        native.waitUntilCompleted()
        syncBoundBuffersFromGpu()
    }

    internal fun registerBoundBuffer(buffer: Buffer) {
        val isFirstBind =
            boundLock.withLock {
                boundBuffers.add(buffer)
            }
        buffer.onBindToCommandBuffer(isFirstBind)
    }

    internal fun syncBoundBuffersFromGpu() {
        val snapshot =
            boundLock.withLock {
                if (syncedAfterCompletion) {
                    emptyList()
                } else {
                    syncedAfterCompletion = true
                    val list = boundBuffers.toList()
                    boundBuffers.clear()
                    list
                }
            }
        for (buf in snapshot) {
            buf.onCommandBufferCompleted()
        }
    }

    companion object {
        fun new(label: String? = null): CommandBuffer {
            val dev =
                NativeDeviceHandle.systemDefault()
                    ?: MetalKernelError.FailedToCreateResource("MTLDevice").raise()
            val cb = dev.newCommandQueue().createCommandBuffer()
            if (label != null) {
                cb.setLabel(label)
            }
            return CommandBuffer(cb)
        }

        internal fun new(raw: NativeCommandBufferHandle): CommandBuffer = CommandBuffer(raw)
    }
}
