// port-lint: source metal/residency_set.rs
package io.github.kotlinmania.candlemetalkernels.metal

class ResidencySet internal constructor(
    internal val native: NativeResidencySetHandle,
) {
    fun raw(): Any? = if (native.isAvailable) native else null

    fun insert(buf: Buffer) {
        native.insert(asAllocation(buf))
    }

    fun remove(buf: Buffer) {
        native.remove(asAllocation(buf))
    }

    companion object {
        fun new(device: Device): ResidencySet = ResidencySet(device.native.newResidencySet())
    }
}

private fun asAllocation(buf: Buffer): NativeBufferHandle = buf.native
