// port-lint: source metal/fence.rs
package io.github.kotlinmania.candlemetalkernels.metal

class Fence internal constructor(
    internal val native: NativeFenceHandle,
) {
    fun raw(): Any = native

    companion object {
        fun new(device: Device): Fence = Fence(device.native.newFence())
    }
}
