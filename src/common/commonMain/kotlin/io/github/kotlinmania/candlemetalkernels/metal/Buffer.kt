// port-lint: source metal/buffer.rs
package io.github.kotlinmania.candlemetalkernels.metal

import io.github.kotlinmania.candlemetalkernels.MetalKernelError

data class NSRange(
    val location: Long,
    val length: Long,
)

data class MTLResourceOptions(
    val value: ULong,
) {
    companion object {
        val StorageModeShared: MTLResourceOptions = MTLResourceOptions(0uL)
        val StorageModeManaged: MTLResourceOptions = MTLResourceOptions(0x10uL)
        val StorageModePrivate: MTLResourceOptions = MTLResourceOptions(0x20uL)
        val HazardTrackingModeUntracked: MTLResourceOptions = MTLResourceOptions(0x100uL)
    }
}

typealias MetalResource = Any
typealias BufferMap = Map<Long, List<Buffer>>

class Buffer internal constructor(
    internal val native: NativeBufferHandle,
    val lengthVal: Long,
    private val shadowData: ByteArray,
    var labelVal: String? = null,
    initialCpuDirty: Boolean = false,
) {
    private val syncLock: NativeMutexHandle = NativeMutexHandle()
    private var cpuDirty: Boolean = initialCpuDirty
    private var gpuInFlightCount: Int = 0
    private var gpuModified: Boolean = false

    constructor(
        lengthVal: Long,
        dataVal: ByteArray = ByteArray(lengthVal.toInt()),
        labelVal: String? = null,
    ) : this(
        native = allocateStandaloneBuffer(lengthVal, dataVal),
        lengthVal = lengthVal,
        shadowData = dataVal,
        labelVal = labelVal,
        initialCpuDirty = false,
    )

    fun contents(): ByteArray = data()

    fun data(): ByteArray =
        syncLock.withLock {
            if (gpuModified && gpuInFlightCount == 0) {
                native.readToHost(shadowData, shadowData.size)
                gpuModified = false
            }
            cpuDirty = true
            shadowData
        }

    fun rawPtr(): Long = native.id

    fun length(): Long = lengthVal

    fun readFloat32(byteOffset: Long): Float {
        val bytes = data()
        val off = byteOffset.toInt()
        val bits =
            (bytes[off].toInt() and 0xFF) or
                ((bytes[off + 1].toInt() and 0xFF) shl 8) or
                ((bytes[off + 2].toInt() and 0xFF) shl 16) or
                ((bytes[off + 3].toInt() and 0xFF) shl 24)
        return Float.fromBits(bits)
    }

    fun writeFloat32(byteOffset: Long, value: Float) {
        val bytes = data()
        putI32Le(bytes, byteOffset.toInt(), value.toRawBits())
    }

    fun readUInt32(byteOffset: Long): UInt {
        val bytes = data()
        val off = byteOffset.toInt()
        val bits =
            (bytes[off].toInt() and 0xFF) or
                ((bytes[off + 1].toInt() and 0xFF) shl 8) or
                ((bytes[off + 2].toInt() and 0xFF) shl 16) or
                ((bytes[off + 3].toInt() and 0xFF) shl 24)
        return bits.toUInt()
    }

    fun didModifyRange(range: NSRange) {
        syncLock.withLock {
            native.writeFromHost(shadowData, shadowData.size)
            native.didModifyRange(range.location, range.length)
            cpuDirty = false
        }
    }

    fun setLabel(label: String) {
        this.labelVal = label
        native.setLabel(label)
    }

    fun asRef(): Buffer = this

    internal fun onBindToCommandBuffer(firstBindInCommandBuffer: Boolean) {
        syncLock.withLock {
            if (cpuDirty && gpuInFlightCount == 0) {
                native.writeFromHost(shadowData, shadowData.size)
                cpuDirty = false
            }
            if (firstBindInCommandBuffer) {
                gpuInFlightCount += 1
            }
            gpuModified = true
        }
    }

    internal fun onCommandBufferCompleted() {
        syncLock.withLock {
            if (gpuInFlightCount > 0) {
                gpuInFlightCount -= 1
            }
            if (gpuInFlightCount == 0 && gpuModified) {
                native.readToHost(shadowData, shadowData.size)
                gpuModified = false
                cpuDirty = false
            }
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is Buffer) return false
        return native.id == other.native.id
    }

    override fun hashCode(): Int = native.id.hashCode()

    companion object {
        fun new(lengthVal: Long, dataVal: ByteArray = ByteArray(lengthVal.toInt())): Buffer =
            Buffer(lengthVal, dataVal)
    }
}

private fun allocateStandaloneBuffer(lengthVal: Long, dataVal: ByteArray): NativeBufferHandle {
    val dev =
        NativeDeviceHandle.systemDefault()
            ?: MetalKernelError.FailedToCreateResource("MTLDevice").raise()
    val opts = MTLResourceOptions.StorageModeShared.value or MTLResourceOptions.HazardTrackingModeUntracked.value
    return if (dataVal.isNotEmpty() && lengthVal > 0L) {
        dev.newBufferWithBytes(dataVal, lengthVal, opts)
    } else {
        dev.newBuffer(lengthVal, opts)
    }
}
