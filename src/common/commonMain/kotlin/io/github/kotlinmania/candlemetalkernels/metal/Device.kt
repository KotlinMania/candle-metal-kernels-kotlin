// port-lint: source metal/device.rs
package io.github.kotlinmania.candlemetalkernels.metal

import io.github.kotlinmania.candlemetalkernels.MetalKernelError

enum class MetalDeviceType {
    Phone,
    BasePro,
    Max,
    Ultra,
    Medium,
}

enum class MTLMathMode {
    Default,
    Fast,
    Relaxed,
}

enum class MTLMathFloatingPointFunctions {
    Fast,
    Precise,
}

class MTLCompileOptions(
    var fastMathEnabled: Boolean = true,
    var mathMode: MTLMathMode = MTLMathMode.Fast,
    var mathFloatingPointFunctions: MTLMathFloatingPointFunctions = MTLMathFloatingPointFunctions.Fast,
) {
    companion object {
        fun new(): MTLCompileOptions = MTLCompileOptions()
    }
}

class Device internal constructor(
    internal val native: NativeDeviceHandle,
) {
    constructor(
        rawVal: Any? = null,
        registryIdVal: Long = 0L,
    ) : this(resolveDeviceHandle(rawVal, registryIdVal))

    fun asRef(): Device = this

    fun registryId(): Long = native.registryId()

    fun newBuffer(length: Long, options: MTLResourceOptions): Buffer {
        val handle = native.newBuffer(length, options.value)
        val shadow = ByteArray(maxOf(length, 0L).toInt())
        return Buffer(handle, length, shadow)
    }

    fun newBufferWithData(pointer: Any?, length: Long, options: MTLResourceOptions): Buffer {
        if (pointer == null) {
            MetalKernelError.InvalidInput("Null pointer").raise()
        }
        val targetLen = maxOf(length, 0L).toInt()
        val encoded = encodeHostDataToBytes(pointer)
        val shadow = ByteArray(targetLen)
        val copyLen = minOf(encoded.size, targetLen)
        if (copyLen > 0) {
            encoded.copyInto(shadow, 0, 0, copyLen)
        }
        val handle = native.newBufferWithBytes(shadow, length, options.value)
        return Buffer(handle, length, shadow)
    }

    fun newLibraryWithSource(source: String, options: MTLCompileOptions? = null): Library =
        Library(native.newLibraryWithSource(source, options), source)

    fun newComputePipelineStateWithFunction(function: Function): ComputePipeline =
        ComputePipeline(native.newComputePipelineStateWithFunction(function.native))

    fun newCommandQueue(): CommandQueue = CommandQueue(native.newCommandQueue())

    fun recommendedMaxWorkingSetSize(): Long = native.recommendedMaxWorkingSetSize()

    fun currentAllocatedSize(): Long = native.currentAllocatedSize()

    fun architectureName(): String = native.architectureName()

    internal fun supportsBfloat(): Boolean = native.supportsBfloat()

    fun deviceType(): MetalDeviceType =
        when (architectureName().lastOrNull()) {
            'p' -> MetalDeviceType.Phone
            'g' -> MetalDeviceType.BasePro
            's' -> MetalDeviceType.Max
            'd' -> MetalDeviceType.Ultra
            else -> MetalDeviceType.Medium
        }

    companion object {
        fun new(raw: Any? = null): Device = Device(resolveDeviceHandle(raw, 0L))

        fun all(): List<Device> = NativeDeviceHandle.all().map(::Device)

        fun systemDefault(): Device? = NativeDeviceHandle.systemDefault()?.let(::Device)
    }
}

private fun resolveDeviceHandle(raw: Any?, registryIdHint: Long): NativeDeviceHandle =
    when (raw) {
        is NativeDeviceHandle -> raw
        is Device -> raw.native
        else -> {
            val allDevices = NativeDeviceHandle.all()
            val matched =
                if (registryIdHint != 0L) {
                    allDevices.firstOrNull { it.registryId() == registryIdHint }
                } else {
                    null
                }
            matched
                ?: NativeDeviceHandle.systemDefault()
                ?: MetalKernelError.FailedToCreateResource("MTLDevice").raise()
        }
    }
