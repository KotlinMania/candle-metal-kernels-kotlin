// port-lint: source metal/compute_pipeline.rs
package io.github.kotlinmania.candlemetalkernels.metal

class ComputePipeline internal constructor(
    internal val native: NativeComputePipelineHandle,
) {
    fun maxTotalThreadsPerThreadgroup(): Long = native.maxTotalThreadsPerThreadgroup()

    fun asRef(): ComputePipeline = this

    companion object {
        internal fun new(raw: NativeComputePipelineHandle): ComputePipeline = ComputePipeline(raw)
    }
}
