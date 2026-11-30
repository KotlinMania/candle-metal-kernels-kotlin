package io.github.kotlinmania.candlemetalkernels.metal

internal expect class NativeMutexHandle() {
    fun <T> withLock(block: () -> T): T
}

internal expect fun platformGetEnv(key: String): String?

internal expect fun platformSetEnv(key: String, value: String)

internal expect fun platformDidModifyRangeBuffer(buffer: NativeBufferHandle, location: Long, length: Long)

internal expect class NativeDeviceHandle {
    fun registryId(): Long

    fun recommendedMaxWorkingSetSize(): Long

    fun currentAllocatedSize(): Long

    fun architectureName(): String

    fun supportsBfloat(): Boolean

    fun newBuffer(length: Long, optionsValue: ULong): NativeBufferHandle

    fun newBufferWithBytes(bytes: ByteArray, length: Long, optionsValue: ULong): NativeBufferHandle

    fun newLibraryWithSource(source: String, options: MTLCompileOptions?): NativeLibraryHandle

    fun newComputePipelineStateWithFunction(function: NativeFunctionHandle): NativeComputePipelineHandle

    fun newCommandQueue(): NativeCommandQueueHandle

    fun newFence(): NativeFenceHandle

    fun newResidencySet(): NativeResidencySetHandle

    companion object {
        fun systemDefault(): NativeDeviceHandle?

        fun all(): List<NativeDeviceHandle>
    }
}

internal expect class NativeBufferHandle {
    val id: Long

    fun length(): Long

    fun setLabel(label: String)

    fun didModifyRange(location: Long, length: Long)

    fun writeFromHost(src: ByteArray, byteCount: Int)

    fun readToHost(dst: ByteArray, byteCount: Int)
}

internal expect class NativeLibraryHandle {
    fun getFunction(name: String, constantValues: ConstantValues?): NativeFunctionHandle
}

internal expect class NativeFunctionHandle {
    val name: String
}

internal expect class NativeComputePipelineHandle {
    fun maxTotalThreadsPerThreadgroup(): Long
}

internal expect class NativeFenceHandle {
    val id: Long
}

internal expect class NativeResidencySetHandle {
    val isAvailable: Boolean

    fun insert(buffer: NativeBufferHandle)

    fun remove(buffer: NativeBufferHandle)
}

internal expect class NativeCommandQueueHandle {
    val device: NativeDeviceHandle

    fun setLabel(label: String?)

    fun addResidencySet(residencySet: NativeResidencySetHandle)

    fun createCommandBuffer(): NativeCommandBufferHandle
}

internal expect class NativeCommandBufferHandle {
    val device: NativeDeviceHandle

    fun label(): String?

    fun setLabel(label: String)

    fun status(): MTLCommandBufferStatus

    fun error(): String?

    fun commit()

    fun enqueue()

    fun waitUntilCompleted()

    fun computeCommandEncoder(): NativeComputeEncoderHandle

    fun blitCommandEncoder(): NativeBlitEncoderHandle
}

internal expect class NativeComputeEncoderHandle {
    fun label(): String?

    fun setLabel(label: String)

    fun setComputePipelineState(pipeline: NativeComputePipelineHandle)

    fun setThreadgroupMemoryLength(length: Long, index: Long)

    fun setBuffer(buffer: NativeBufferHandle?, offset: Long, index: Long)

    fun setBytes(bytes: ByteArray, length: Long, index: Long)

    fun dispatchThreads(threadsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize)

    fun dispatchThreadGroups(threadgroupsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize)

    fun insertMemoryBarrier()

    fun waitForFence(fence: NativeFenceHandle)

    fun updateFence(fence: NativeFenceHandle)

    fun pushDebugGroup(label: String)

    fun popDebugGroup()

    fun endEncoding()
}

internal expect class NativeBlitEncoderHandle {
    fun label(): String?

    fun setLabel(label: String)

    fun waitForFence(fence: NativeFenceHandle)

    fun updateFence(fence: NativeFenceHandle)

    fun copyFromBuffer(
        sourceBuffer: NativeBufferHandle,
        sourceOffset: Long,
        destinationBuffer: NativeBufferHandle,
        destinationOffset: Long,
        size: Long,
    )

    fun fillBuffer(buffer: NativeBufferHandle, rangeStart: Long, rangeLength: Long, value: UByte)

    fun endEncoding()
}
