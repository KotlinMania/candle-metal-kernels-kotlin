@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class, kotlinx.cinterop.BetaInteropApi::class)

package io.github.kotlinmania.candlemetalkernels.metal

import io.github.kotlinmania.candlemetalkernels.MetalKernelError
import kotlinx.cinterop.ByteVar
import kotlinx.cinterop.FloatVar
import kotlinx.cinterop.ObjCObjectVar
import kotlinx.cinterop.ULongVar
import kotlinx.cinterop.UShortVar
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.alloc
import kotlinx.cinterop.memScoped
import kotlinx.cinterop.ptr
import kotlinx.cinterop.toKString
import kotlinx.cinterop.usePinned
import kotlinx.cinterop.value
import platform.Foundation.NSError
import platform.Foundation.NSLock
import platform.Foundation.NSMakeRange
import platform.Foundation.valueForKey
import platform.Metal.MTLArchitecture
import platform.Metal.MTLBarrierScopeBuffers
import platform.Metal.MTLBlitCommandEncoderProtocol
import platform.Metal.MTLBufferProtocol
import platform.Metal.MTLCommandBufferProtocol
import platform.Metal.MTLCommandBufferStatusCommitted
import platform.Metal.MTLCommandBufferStatusCompleted
import platform.Metal.MTLCommandBufferStatusEnqueued
import platform.Metal.MTLCommandBufferStatusError
import platform.Metal.MTLCommandBufferStatusNotEnqueued
import platform.Metal.MTLCommandBufferStatusScheduled
import platform.Metal.MTLCommandQueueProtocol
import platform.Metal.MTLComputeCommandEncoderProtocol
import platform.Metal.MTLComputePipelineStateProtocol
import platform.Metal.MTLCopyAllDevices
import platform.Metal.MTLCreateSystemDefaultDevice
import platform.Metal.MTLDataTypeBool
import platform.Metal.MTLDataTypeFloat
import platform.Metal.MTLDataTypeULong
import platform.Metal.MTLDataTypeUShort
import platform.Metal.MTLDeviceProtocol
import platform.Metal.MTLDispatchType
import platform.Metal.MTLFenceProtocol
import platform.Metal.MTLFunctionConstantValues
import platform.Metal.MTLFunctionProtocol
import platform.Metal.MTLGPUFamilyApple6
import platform.Metal.MTLLibraryProtocol
import platform.Metal.MTLMathFloatingPointFunctionsFast
import platform.Metal.MTLMathFloatingPointFunctionsPrecise
import platform.Metal.MTLMathModeFast
import platform.Metal.MTLMathModeRelaxed
import platform.Metal.MTLMathModeSafe
import platform.Metal.MTLResidencySetDescriptor
import platform.Metal.MTLResidencySetProtocol
import platform.Metal.MTLSizeMake
import platform.darwin.NSObject
import platform.posix.getenv
import platform.posix.memcpy
import platform.posix.setenv
import kotlin.concurrent.atomics.AtomicLong

private val nextNativeHandleId: AtomicLong = AtomicLong(1L)

internal actual class NativeMutexHandle actual constructor() {
    private val lock: NSLock = NSLock()

    actual fun <T> withLock(block: () -> T): T {
        lock.lock()
        try {
            return block()
        } finally {
            lock.unlock()
        }
    }
}

internal actual fun platformGetEnv(key: String): String? = getenv(key)?.toKString()

internal actual fun platformSetEnv(key: String, value: String) {
    setenv(key, value, 1)
}

internal actual class NativeDeviceHandle(
    internal val raw: MTLDeviceProtocol,
) {
    actual fun registryId(): Long = raw.registryID().toLong()

    actual fun recommendedMaxWorkingSetSize(): Long = raw.recommendedMaxWorkingSetSize().toLong()

    actual fun currentAllocatedSize(): Long = raw.currentAllocatedSize().toLong()

    actual fun architectureName(): String {
        val nsObj = raw as? NSObject ?: return "unknown"
        val arch = nsObj.valueForKey("architecture") as? MTLArchitecture ?: return "unknown"
        return arch.name
    }

    actual fun supportsBfloat(): Boolean = raw.supportsFamily(MTLGPUFamilyApple6)

    actual fun newBuffer(length: Long, optionsValue: ULong): NativeBufferHandle {
        val allocLength = maxOf(length, 1L).toULong()
        val rawBuf =
            raw.newBufferWithLength(allocLength, optionsValue)
                ?: MetalKernelError.FailedToCreateResource("Buffer").raise()
        return NativeBufferHandle(rawBuf)
    }

    actual fun newBufferWithBytes(bytes: ByteArray, length: Long, optionsValue: ULong): NativeBufferHandle {
        if (length <= 0L || bytes.isEmpty()) {
            return newBuffer(length, optionsValue)
        }
        val copyCount = minOf(bytes.size.toLong(), length).toULong()
        val rawBuf =
            bytes.usePinned { pinned ->
                raw.newBufferWithBytes(pinned.addressOf(0), copyCount, optionsValue)
            } ?: MetalKernelError.FailedToCreateResource("Buffer").raise()
        return NativeBufferHandle(rawBuf)
    }

    actual fun newLibraryWithSource(source: String, options: MTLCompileOptions?): NativeLibraryHandle {
        val mtlOpts =
            options?.let { opts ->
                platform.Metal.MTLCompileOptions().apply {
                    mathMode =
                        when (opts.mathMode) {
                            MTLMathMode.Fast -> MTLMathModeFast
                            MTLMathMode.Relaxed -> MTLMathModeRelaxed
                            MTLMathMode.Default -> MTLMathModeSafe
                        }
                    mathFloatingPointFunctions =
                        when (opts.mathFloatingPointFunctions) {
                            MTLMathFloatingPointFunctions.Fast -> MTLMathFloatingPointFunctionsFast
                            MTLMathFloatingPointFunctions.Precise -> MTLMathFloatingPointFunctionsPrecise
                        }
                    fastMathEnabled = opts.fastMathEnabled
                }
            }
        val rawLib =
            memScoped {
                val err = alloc<ObjCObjectVar<NSError?>>()
                raw.newLibraryWithSource(source, mtlOpts, err.ptr)
                    ?: MetalKernelError
                        .LoadLibraryError(
                            err.value?.localizedDescription ?: "Failed to compile Metal shader library",
                        ).raise()
            }
        return NativeLibraryHandle(rawLib)
    }

    actual fun newComputePipelineStateWithFunction(function: NativeFunctionHandle): NativeComputePipelineHandle {
        val rawPipeline =
            memScoped {
                val err = alloc<ObjCObjectVar<NSError?>>()
                raw.newComputePipelineStateWithFunction(function.raw, err.ptr)
                    ?: MetalKernelError
                        .FailedToCreatePipeline(
                            err.value?.localizedDescription ?: "Failed to create compute pipeline",
                        ).raise()
            }
        return NativeComputePipelineHandle(rawPipeline)
    }

    actual fun newCommandQueue(): NativeCommandQueueHandle {
        val queue =
            raw.newCommandQueue()
                ?: MetalKernelError.FailedToCreateResource("CommandQueue").raise()
        return NativeCommandQueueHandle(queue)
    }

    actual fun newFence(): NativeFenceHandle {
        val fence =
            raw.newFence()
                ?: MetalKernelError.FailedToCreateResource("Fence").raise()
        return NativeFenceHandle(fence)
    }

    actual fun newResidencySet(): NativeResidencySetHandle =
        memScoped {
            val descriptor = MTLResidencySetDescriptor()
            val err = alloc<ObjCObjectVar<NSError?>>()
            val set = raw.newResidencySetWithDescriptor(descriptor, err.ptr)
            set?.requestResidency()
            NativeResidencySetHandle(set)
        }

    actual companion object {
        actual fun systemDefault(): NativeDeviceHandle? =
            MTLCreateSystemDefaultDevice()?.let(::NativeDeviceHandle)
                ?: all().firstOrNull()

        actual fun all(): List<NativeDeviceHandle> =
            MTLCopyAllDevices()
                .mapNotNull { it as? MTLDeviceProtocol }
                .map(::NativeDeviceHandle)
    }
}

internal actual class NativeBufferHandle(
    internal val raw: MTLBufferProtocol,
) {
    actual val id: Long = nextNativeHandleId.fetchAndAdd(1L)

    actual fun length(): Long = raw.length().toLong()

    actual fun setLabel(label: String) {
        raw.setLabel(label)
    }

    actual fun didModifyRange(location: Long, length: Long) {
        if (length > 0L) {
            platformDidModifyRangeBuffer(this, location, length)
        }
    }

    actual fun writeFromHost(src: ByteArray, byteCount: Int) {
        if (byteCount <= 0 || src.isEmpty()) return
        val ptr = raw.contents() ?: return
        val count = minOf(byteCount, src.size, raw.length().toInt())
        if (count > 0) {
            src.usePinned { pinned ->
                memcpy(ptr, pinned.addressOf(0), count.toULong())
            }
        }
    }

    actual fun readToHost(dst: ByteArray, byteCount: Int) {
        if (byteCount <= 0 || dst.isEmpty()) return
        val ptr = raw.contents() ?: return
        val count = minOf(byteCount, dst.size, raw.length().toInt())
        if (count > 0) {
            dst.usePinned { pinned ->
                memcpy(pinned.addressOf(0), ptr, count.toULong())
            }
        }
    }
}

internal actual class NativeLibraryHandle(
    internal val raw: MTLLibraryProtocol,
) {
    actual fun getFunction(name: String, constantValues: ConstantValues?): NativeFunctionHandle {
        val rawFn =
            if (constantValues == null) {
                raw.newFunctionWithName(name)
                    ?: MetalKernelError.LoadFunctionError(name).raise()
            } else {
                memScoped {
                    val mtlConstants = MTLFunctionConstantValues()
                    for (item in constantValues.values) {
                        val idx = item.index.toULong()
                        when (val value = item.value) {
                            is Value.USize -> {
                                val slot = alloc<ULongVar>()
                                slot.value = value.value.toULong()
                                mtlConstants.setConstantValue(slot.ptr, MTLDataTypeULong, idx)
                            }

                            is Value.F32 -> {
                                val slot = alloc<FloatVar>()
                                slot.value = value.value
                                mtlConstants.setConstantValue(slot.ptr, MTLDataTypeFloat, idx)
                            }

                            is Value.U16 -> {
                                val slot = alloc<UShortVar>()
                                slot.value = value.value
                                mtlConstants.setConstantValue(slot.ptr, MTLDataTypeUShort, idx)
                            }

                            is Value.Bool -> {
                                val slot = alloc<ByteVar>()
                                slot.value = if (value.value) 1 else 0
                                mtlConstants.setConstantValue(slot.ptr, MTLDataTypeBool, idx)
                            }
                        }
                    }
                    val err = alloc<ObjCObjectVar<NSError?>>()
                    raw.newFunctionWithName(name, mtlConstants, err.ptr)
                        ?: MetalKernelError
                            .LoadFunctionError(err.value?.localizedDescription ?: name)
                            .raise()
                }
            }
        return NativeFunctionHandle(rawFn, name)
    }
}

internal actual class NativeFunctionHandle(
    internal val raw: MTLFunctionProtocol,
    actual val name: String,
)

internal actual class NativeComputePipelineHandle(
    internal val raw: MTLComputePipelineStateProtocol,
) {
    actual fun maxTotalThreadsPerThreadgroup(): Long = raw.maxTotalThreadsPerThreadgroup().toLong()
}

internal actual class NativeFenceHandle(
    internal val raw: MTLFenceProtocol,
) {
    actual val id: Long = nextNativeHandleId.fetchAndAdd(1L)
}

internal actual class NativeResidencySetHandle(
    internal val raw: MTLResidencySetProtocol?,
) {
    actual val isAvailable: Boolean
        get() = raw != null

    actual fun insert(buffer: NativeBufferHandle) {
        val set = raw ?: return
        set.addAllocation(buffer.raw)
        set.commit()
    }

    actual fun remove(buffer: NativeBufferHandle) {
        val set = raw ?: return
        set.removeAllocation(buffer.raw)
        set.commit()
    }
}

internal actual class NativeCommandQueueHandle(
    internal val raw: MTLCommandQueueProtocol,
) {
    actual val device: NativeDeviceHandle
        get() = NativeDeviceHandle(raw.device)

    actual fun setLabel(label: String?) {
        raw.setLabel(label)
    }

    actual fun addResidencySet(residencySet: NativeResidencySetHandle) {
        val set = residencySet.raw ?: return
        raw.addResidencySet(set)
    }

    actual fun createCommandBuffer(): NativeCommandBufferHandle {
        val cb =
            raw.commandBuffer()
                ?: MetalKernelError.FailedToCreateResource("CommandBuffer").raise()
        return NativeCommandBufferHandle(cb)
    }
}

internal actual class NativeCommandBufferHandle(
    internal val raw: MTLCommandBufferProtocol,
) {
    actual val device: NativeDeviceHandle
        get() = NativeDeviceHandle(raw.device)

    actual fun label(): String? = raw.label

    actual fun setLabel(label: String) {
        raw.setLabel(label)
    }

    actual fun status(): MTLCommandBufferStatus =
        when (raw.status) {
            MTLCommandBufferStatusNotEnqueued -> MTLCommandBufferStatus.NotEnqueued
            MTLCommandBufferStatusEnqueued -> MTLCommandBufferStatus.Enqueued
            MTLCommandBufferStatusCommitted -> MTLCommandBufferStatus.Committed
            MTLCommandBufferStatusScheduled -> MTLCommandBufferStatus.Scheduled
            MTLCommandBufferStatusCompleted -> MTLCommandBufferStatus.Completed
            MTLCommandBufferStatusError -> MTLCommandBufferStatus.Error
            else -> MTLCommandBufferStatus.NotEnqueued
        }

    actual fun error(): String? = raw.error?.localizedDescription

    actual fun commit() {
        raw.commit()
    }

    actual fun enqueue() {
        raw.enqueue()
    }

    actual fun waitUntilCompleted() {
        raw.waitUntilCompleted()
    }

    actual fun computeCommandEncoder(): NativeComputeEncoderHandle {
        val enc =
            raw.computeCommandEncoderWithDispatchType(MTLDispatchType.MTLDispatchTypeConcurrent)
                ?: MetalKernelError.FailedToCreateResource("ComputeCommandEncoder").raise()
        return NativeComputeEncoderHandle(enc)
    }

    actual fun blitCommandEncoder(): NativeBlitEncoderHandle {
        val enc =
            raw.blitCommandEncoder()
                ?: MetalKernelError.FailedToCreateResource("BlitCommandEncoder").raise()
        return NativeBlitEncoderHandle(enc)
    }
}

internal actual class NativeComputeEncoderHandle(
    internal val raw: MTLComputeCommandEncoderProtocol,
) {
    actual fun label(): String? = raw.label

    actual fun setLabel(label: String) {
        raw.setLabel(label)
    }

    actual fun setComputePipelineState(pipeline: NativeComputePipelineHandle) {
        raw.setComputePipelineState(pipeline.raw)
    }

    actual fun setThreadgroupMemoryLength(length: Long, index: Long) {
        raw.setThreadgroupMemoryLength(length.toULong(), index.toULong())
    }

    actual fun setBuffer(buffer: NativeBufferHandle?, offset: Long, index: Long) {
        raw.setBuffer(buffer?.raw, offset.toULong(), index.toULong())
    }

    actual fun setBytes(bytes: ByteArray, length: Long, index: Long) {
        if (length <= 0L || bytes.isEmpty()) return
        val byteLen = minOf(length, bytes.size.toLong()).toULong()
        bytes.usePinned { pinned ->
            raw.setBytes(pinned.addressOf(0), byteLen, index.toULong())
        }
    }

    actual fun dispatchThreads(threadsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize) {
        raw.dispatchThreads(
            MTLSizeMake(
                threadsPerGrid.width.toULong(),
                threadsPerGrid.height.toULong(),
                threadsPerGrid.depth.toULong(),
            ),
            MTLSizeMake(
                threadsPerThreadgroup.width.toULong(),
                threadsPerThreadgroup.height.toULong(),
                threadsPerThreadgroup.depth.toULong(),
            ),
        )
    }

    actual fun dispatchThreadGroups(threadgroupsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize) {
        raw.dispatchThreadgroups(
            MTLSizeMake(
                threadgroupsPerGrid.width.toULong(),
                threadgroupsPerGrid.height.toULong(),
                threadgroupsPerGrid.depth.toULong(),
            ),
            MTLSizeMake(
                threadsPerThreadgroup.width.toULong(),
                threadsPerThreadgroup.height.toULong(),
                threadsPerThreadgroup.depth.toULong(),
            ),
        )
    }

    actual fun insertMemoryBarrier() {
        raw.memoryBarrierWithScope(MTLBarrierScopeBuffers)
    }

    actual fun waitForFence(fence: NativeFenceHandle) {
        raw.waitForFence(fence.raw)
    }

    actual fun updateFence(fence: NativeFenceHandle) {
        raw.updateFence(fence.raw)
    }

    actual fun pushDebugGroup(label: String) {
        raw.pushDebugGroup(label)
    }

    actual fun popDebugGroup() {
        raw.popDebugGroup()
    }

    actual fun endEncoding() {
        raw.endEncoding()
    }
}

internal actual class NativeBlitEncoderHandle(
    internal val raw: MTLBlitCommandEncoderProtocol,
) {
    actual fun label(): String? = raw.label

    actual fun setLabel(label: String) {
        raw.setLabel(label)
    }

    actual fun waitForFence(fence: NativeFenceHandle) {
        raw.waitForFence(fence.raw)
    }

    actual fun updateFence(fence: NativeFenceHandle) {
        raw.updateFence(fence.raw)
    }

    actual fun copyFromBuffer(
        sourceBuffer: NativeBufferHandle,
        sourceOffset: Long,
        destinationBuffer: NativeBufferHandle,
        destinationOffset: Long,
        size: Long,
    ) {
        raw.copyFromBuffer(
            sourceBuffer.raw,
            sourceOffset.toULong(),
            destinationBuffer.raw,
            destinationOffset.toULong(),
            size.toULong(),
        )
    }

    actual fun fillBuffer(buffer: NativeBufferHandle, rangeStart: Long, rangeLength: Long, value: UByte) {
        raw.fillBuffer(buffer.raw, NSMakeRange(rangeStart.toULong(), rangeLength.toULong()), value)
    }

    actual fun endEncoding() {
        raw.endEncoding()
    }
}
