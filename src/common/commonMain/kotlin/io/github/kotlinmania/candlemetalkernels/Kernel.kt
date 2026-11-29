// port-lint: source kernel.rs
package io.github.kotlinmania.candlemetalkernels

import io.github.kotlinmania.candlemetalkernels.metal.ComputePipeline
import io.github.kotlinmania.candlemetalkernels.metal.ConstantValues
import io.github.kotlinmania.candlemetalkernels.metal.Device
import io.github.kotlinmania.candlemetalkernels.metal.Function
import io.github.kotlinmania.candlemetalkernels.metal.Library
import io.github.kotlinmania.candlemetalkernels.metal.MTLCompileOptions
import io.github.kotlinmania.candlemetalkernels.metal.MTLMathFloatingPointFunctions
import io.github.kotlinmania.candlemetalkernels.metal.MTLMathMode
import io.github.kotlinmania.candlemetalkernels.metal.NativeMutexHandle

sealed class KernelName {
    data class Ref(
        val name: String,
    ) : KernelName()

    data class Value(
        val name: String,
    ) : KernelName()

    fun asRef(): String =
        when (this) {
            is Ref -> name
            is Value -> name
        }

    fun hash(): Int = asRef().hashCode()

    fun eq(other: KernelName): Boolean = asRef() == other.asRef()

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is KernelName) return false
        return asRef() == other.asRef()
    }

    override fun hashCode(): Int = asRef().hashCode()

    companion object {
        fun from(value: String): KernelName = Value(value)
    }
}

internal typealias Libraries = MutableMap<Source, Library>
internal typealias Pipelines = MutableMap<Pair<KernelName, ConstantValues?>, ComputePipeline>

class Kernels {
    private val librariesLock: NativeMutexHandle = NativeMutexHandle()
    private val pipelinesLock: NativeMutexHandle = NativeMutexHandle()
    private val libraries: Libraries = mutableMapOf()
    private val pipelines: Pipelines = mutableMapOf()

    private fun getLibrarySource(source: Source): String =
        when (source) {
            Source.Affine -> AFFINE
            Source.Binary -> BINARY
            Source.Cast -> CAST
            Source.Conv -> CONV
            Source.Fill -> FILL
            Source.Gemm -> MLX_GEMM
            Source.Gemv -> GEMV
            Source.Indexing -> INDEXING
            Source.MlxSort -> MLX_SORT
            Source.Quantized -> QUANTIZED
            Source.Random -> RANDOM
            Source.Reduce -> REDUCE
            Source.Sort -> SORT
            Source.Ternary -> TERNARY
            Source.Unary -> UNARY
            Source.Sdpa -> SDPA
        }

    fun loadLibrary(device: Device, source: Source): Library =
        librariesLock.withLock {
            val existing = libraries[source]
            if (existing != null) {
                existing
            } else {
                val sourceContent = getLibrarySource(source)
                val compileOptions = getCompileOptions()
                val lib = device.newLibraryWithSource(sourceContent, compileOptions)
                libraries[source] = lib
                lib
            }
        }

    private fun loadFunction(
        device: Device,
        source: Source,
        name: String,
        constants: ConstantValues? = null,
    ): Function {
        val lib = loadLibrary(device, source)
        return lib.getFunction(name, constants)
    }

    fun loadPipelineWithConstants(
        device: Device,
        source: Source,
        name: KernelName,
        constants: ConstantValues? = null,
    ): ComputePipeline {
        val key = Pair(name, constants)
        val cached = pipelinesLock.withLock { pipelines[key] }
        if (cached != null) return cached
        val func = loadFunction(device, source, name.asRef(), constants)
        val pipeline = device.newComputePipelineStateWithFunction(func)
        return pipelinesLock.withLock {
            val raced = pipelines[key]
            if (raced != null) {
                raced
            } else {
                pipelines[key] = pipeline
                pipeline
            }
        }
    }

    fun loadPipelineWithConstants(
        device: Device,
        source: Source,
        name: String,
        constants: ConstantValues? = null,
    ): ComputePipeline = loadPipelineWithConstants(device, source, KernelName.from(name), constants)

    fun loadPipeline(
        device: Device,
        source: Source,
        name: String,
    ): ComputePipeline = loadPipelineWithConstants(device, source, KernelName.from(name), null)

    fun loadPipeline(
        device: Device,
        source: Source,
        name: KernelName,
    ): ComputePipeline = loadPipelineWithConstants(device, source, name, null)

    companion object {
        fun default(): Kernels = Kernels()

        fun new(): Kernels = Kernels()
    }
}

private fun getCompileOptions(): MTLCompileOptions {
    val compileOptions = MTLCompileOptions.new()
    val fastMathEnabled = getEnvBool("CANDLE_METAL_ENABLE_FAST_MATH", true)
    if (fastMathEnabled) {
        compileOptions.mathMode = MTLMathMode.Fast
        compileOptions.mathFloatingPointFunctions = MTLMathFloatingPointFunctions.Fast
    } else {
        compileOptions.mathMode = MTLMathMode.Relaxed
        compileOptions.mathFloatingPointFunctions = MTLMathFloatingPointFunctions.Precise
    }
    compileOptions.fastMathEnabled = fastMathEnabled
    return compileOptions
}
