// port-lint: tests tests.rs
package io.github.kotlinmania.candlemetalkernels

import io.github.kotlinmania.candlemetalkernels.kernels.AttnMaskParams
import io.github.kotlinmania.candlemetalkernels.kernels.AttnParams
import io.github.kotlinmania.candlemetalkernels.kernels.CallConvTranspose2dCfg
import io.github.kotlinmania.candlemetalkernels.kernels.Copy2d
import io.github.kotlinmania.candlemetalkernels.kernels.GemmDType
import io.github.kotlinmania.candlemetalkernels.kernels.GemmParams
import io.github.kotlinmania.candlemetalkernels.kernels.GgmlDType
import io.github.kotlinmania.candlemetalkernels.kernels.Kernel
import io.github.kotlinmania.candlemetalkernels.kernels.SdpaDType
import io.github.kotlinmania.candlemetalkernels.kernels.UnaryContiguous
import io.github.kotlinmania.candlemetalkernels.kernels.UnaryStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callAffine
import io.github.kotlinmania.candlemetalkernels.kernels.callAffineStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callArgSort
import io.github.kotlinmania.candlemetalkernels.kernels.callBinaryContiguous
import io.github.kotlinmania.candlemetalkernels.kernels.callBinaryStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callCastContiguous
import io.github.kotlinmania.candlemetalkernels.kernels.callCastStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callCol2im1d
import io.github.kotlinmania.candlemetalkernels.kernels.callConstFill
import io.github.kotlinmania.candlemetalkernels.kernels.callConstSetContiguous
import io.github.kotlinmania.candlemetalkernels.kernels.callConstSetStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callConvTranspose1d
import io.github.kotlinmania.candlemetalkernels.kernels.callConvTranspose2d
import io.github.kotlinmania.candlemetalkernels.kernels.callCopy2d
import io.github.kotlinmania.candlemetalkernels.kernels.callElu
import io.github.kotlinmania.candlemetalkernels.kernels.callEluStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callGather
import io.github.kotlinmania.candlemetalkernels.kernels.callIm2col1dStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callIm2colStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callIndexAdd
import io.github.kotlinmania.candlemetalkernels.kernels.callIndexSelect
import io.github.kotlinmania.candlemetalkernels.kernels.callLastSoftmax
import io.github.kotlinmania.candlemetalkernels.kernels.callLayerNorm
import io.github.kotlinmania.candlemetalkernels.kernels.callMlxArgSort
import io.github.kotlinmania.candlemetalkernels.kernels.callMlxGemm
import io.github.kotlinmania.candlemetalkernels.kernels.callPool2d
import io.github.kotlinmania.candlemetalkernels.kernels.callPowf
import io.github.kotlinmania.candlemetalkernels.kernels.callPowfStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callQuantizedMatmulMmT
import io.github.kotlinmania.candlemetalkernels.kernels.callQuantizedMatmulMvT
import io.github.kotlinmania.candlemetalkernels.kernels.callRandomNormal
import io.github.kotlinmania.candlemetalkernels.kernels.callRandomUniform
import io.github.kotlinmania.candlemetalkernels.kernels.callReduceContiguous
import io.github.kotlinmania.candlemetalkernels.kernels.callReduceStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callRmsNorm
import io.github.kotlinmania.candlemetalkernels.kernels.callRope
import io.github.kotlinmania.candlemetalkernels.kernels.callRopeI
import io.github.kotlinmania.candlemetalkernels.kernels.callRopeThd
import io.github.kotlinmania.candlemetalkernels.kernels.callScatter
import io.github.kotlinmania.candlemetalkernels.kernels.callSdpaFull
import io.github.kotlinmania.candlemetalkernels.kernels.callSdpaVector
import io.github.kotlinmania.candlemetalkernels.kernels.callSdpaVector2pass
import io.github.kotlinmania.candlemetalkernels.kernels.callUnaryContiguous
import io.github.kotlinmania.candlemetalkernels.kernels.callUnaryStrided
import io.github.kotlinmania.candlemetalkernels.kernels.callUpsampleBilinear2d
import io.github.kotlinmania.candlemetalkernels.kernels.callUpsampleNearest2d
import io.github.kotlinmania.candlemetalkernels.kernels.callWhereCond
import io.github.kotlinmania.candlemetalkernels.kernels.checkBatchCollapse
import io.github.kotlinmania.candlemetalkernels.kernels.selectTileConfig
import io.github.kotlinmania.candlemetalkernels.kernels.shouldUseSplitK
import io.github.kotlinmania.candlemetalkernels.metal.Buffer
import io.github.kotlinmania.candlemetalkernels.metal.BufferRange
import io.github.kotlinmania.candlemetalkernels.metal.Commands
import io.github.kotlinmania.candlemetalkernels.metal.ConstantValue
import io.github.kotlinmania.candlemetalkernels.metal.ConstantValues
import io.github.kotlinmania.candlemetalkernels.metal.Device
import io.github.kotlinmania.candlemetalkernels.metal.MetalDeviceType
import io.github.kotlinmania.candlemetalkernels.metal.ResidencySet
import io.github.kotlinmania.candlemetalkernels.metal.Value
import io.github.kotlinmania.candlemetalkernels.metal.encodeHostDataToBytes
import io.github.kotlinmania.candlemetalkernels.metal.platformGetEnv
import io.github.kotlinmania.candlemetalkernels.metal.platformSetEnv
import io.github.kotlinmania.half.BF16
import io.github.kotlinmania.half.F16
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.reflect.KClass
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

private fun commands(device: Device): Commands {
    val queue = device.newCommandQueue()
    val residencySet = ResidencySet.new(device)
    return Commands.new(queue, residencySet)
}

private inline fun <reified T : Any> elemByteWidth(): Int = elemByteWidthForClass(T::class)

private fun elemByteWidthForClass(cls: KClass<*>): Int =
    when (cls) {
        UByte::class, Byte::class -> 1
        F16::class, BF16::class, Short::class, UShort::class -> 2
        Float::class, UInt::class, Int::class -> 4
        Long::class, ULong::class, Double::class -> 8
        else -> error("Unsupported element type: $cls")
    }

private inline fun <reified T : Any> readToVec(buffer: Buffer, n: Int): List<T> {
    val cls = T::class
    val bytes = buffer.contents()
    val width = elemByteWidthForClass(cls)
    return List(n) { index ->
        val base = index * width
        val value: Any =
            when (cls) {
                UByte::class -> bytes[base].toUByte()
                Byte::class -> bytes[base]
                F16::class -> {
                    val bits = (bytes[base].toInt() and 0xFF) or ((bytes[base + 1].toInt() and 0xFF) shl 8)
                    F16.fromBits(bits.toUShort())
                }

                BF16::class -> {
                    val bits = (bytes[base].toInt() and 0xFF) or ((bytes[base + 1].toInt() and 0xFF) shl 8)
                    BF16.fromBits(bits.toUShort())
                }

                UInt::class -> {
                    val bits =
                        (bytes[base].toInt() and 0xFF) or
                            ((bytes[base + 1].toInt() and 0xFF) shl 8) or
                            ((bytes[base + 2].toInt() and 0xFF) shl 16) or
                            ((bytes[base + 3].toInt() and 0xFF) shl 24)
                    bits.toUInt()
                }

                Int::class ->
                    (bytes[base].toInt() and 0xFF) or
                        ((bytes[base + 1].toInt() and 0xFF) shl 8) or
                        ((bytes[base + 2].toInt() and 0xFF) shl 16) or
                        ((bytes[base + 3].toInt() and 0xFF) shl 24)

                Float::class -> {
                    val bits =
                        (bytes[base].toInt() and 0xFF) or
                            ((bytes[base + 1].toInt() and 0xFF) shl 8) or
                            ((bytes[base + 2].toInt() and 0xFF) shl 16) or
                            ((bytes[base + 3].toInt() and 0xFF) shl 24)
                    Float.fromBits(bits)
                }

                Long::class -> {
                    var bits = 0L
                    for (b in 0 until 8) {
                        bits = bits or ((bytes[base + b].toLong() and 0xFFL) shl (b * 8))
                    }
                    bits
                }

                else -> error("Unsupported element type: $cls")
            }
        value as T
    }
}

private inline fun <reified T : Any> newBuffer(device: Device, data: List<T>): Buffer {
    val bytes = encodeHostDataToBytes(data)
    return device.newBufferWithData(bytes, bytes.size.toLong(), RESOURCE_OPTIONS)
}

private fun isSimulatorProcess(): Boolean =
    !platformGetEnv("SIMULATOR_UDID").isNullOrEmpty() || !platformGetEnv("SIMULATOR_DEVICE_NAME").isNullOrEmpty()

private fun deviceOrNull(): Device? {
    val dev = Device.systemDefault()
    if (dev != null) return dev
    if (isSimulatorProcess()) return null
    error("No default Metal device available")
}

private inline fun withMetalGpu(requireBfloat: Boolean = false, block: () -> Unit) {
    val dev = deviceOrNull() ?: return
    if (requireBfloat && !dev.supportsBfloat()) {
        check(isSimulatorProcess()) { "Expected hardware bfloat support on non-simulator Apple Silicon Metal device" }
        return
    }
    block()
}

private fun device(): Device = Device.systemDefault() ?: error("No default Metal device available")

private fun rustRound(v: Float): Float =
    if (v >= 0.0f) floor(v + 0.5f) else ceil(v - 0.5f)

private fun approx(v: List<Float>, digits: Int): List<Float> {
    val b = 10.0f.pow(digits)
    return v.map { t ->
        val r = rustRound(t * b) / b
        if (r == 0.0f) 0.0f else r
    }
}

private fun approxF16(v: List<F16>, digits: Int): List<Float> {
    val b = 10.0f.pow(digits)
    return v.map { t ->
        val r = rustRound(t.toF32() * b) / b
        if (r == 0.0f) 0.0f else r
    }
}

private fun approxBf16(v: List<BF16>, digits: Int): List<Float> {
    val b = 10.0f.pow(digits)
    return v.map { t ->
        val r = rustRound(t.toF32() * b) / b
        if (r == 0.0f) 0.0f else r
    }
}

private inline fun <reified T : Any> run(v: List<T>, name: Kernel): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val output = newBuffer(dev, v)
    callUnaryContiguous(
        dev,
        encoder,
        kernels,
        name,
        elemByteWidth<T>().toLong(),
        v.size.toLong(),
        BufferOffset(input, 0L),
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, v.size)
}

private inline fun <reified T : Any> runBinary(x: List<T>, y: List<T>, name: String): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val left = newBuffer(dev, x)
    val right = newBuffer(dev, y)
    val output = dev.newBuffer((x.size * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    callBinaryContiguous(
        dev,
        encoder,
        kernels,
        name,
        elemByteWidth<T>().toLong(),
        x.size.toLong(),
        BufferOffset.zeroOffset(left),
        BufferOffset.zeroOffset(right),
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, x.size)
}

private inline fun <reified T : Any> runStrided(
    v: List<T>,
    kernel: Kernel,
    shape: List<Long>,
    strides: List<Long>,
    offset: Long,
): List<T> {
    val dev = device()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val outputB = newBuffer(dev, v)
    val kernels = Kernels.new()
    callUnaryStrided(
        dev,
        encoder,
        kernels,
        kernel,
        shape,
        BufferOffset(input, offset),
        strides,
        BufferOffset(outputB, 0L),
    )
    cmds.waitUntilCompleted()
    return readToVec(outputB, v.size)
}

private inline fun <reified T : Any, reified U : Any> runCast(v: List<T>, name: String): List<U> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val output = dev.newBuffer((v.size * elemByteWidth<U>()).toLong(), RESOURCE_OPTIONS)
    callCastContiguous(
        dev,
        encoder,
        kernels,
        name,
        elemByteWidth<T>().toLong(),
        v.size.toLong(),
        BufferOffset.zeroOffset(input),
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, v.size)
}

private inline fun <reified T : Any> runAffine(v: List<T>, mul: Double, add: Double): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val output = newBuffer(dev, v)
    callAffine(
        dev,
        encoder,
        kernels,
        "affine_f32",
        elemByteWidth<T>().toLong(),
        v.size.toLong(),
        BufferOffset.zeroOffset(input),
        output,
        mul.toFloat(),
        add.toFloat(),
    )
    cmds.waitUntilCompleted()
    return readToVec(output, v.size)
}

private inline fun <reified T : Any> runAffineStrided(
    v: List<T>,
    shape: List<Long>,
    strides: List<Long>,
    mul: Double,
    add: Double,
): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val output = newBuffer(dev, v)
    callAffineStrided(
        dev,
        encoder,
        kernels,
        "affine_f32_strided",
        shape,
        BufferOffset.zeroOffset(input),
        strides,
        output,
        mul.toFloat(),
        add.toFloat(),
    )
    cmds.waitUntilCompleted()
    val len = shape.fold(1L) { acc, d -> acc * d }.toInt()
    return readToVec(output, len)
}

private inline fun <reified T : Any> runMlxSort(v: List<T>, ncols: Int): List<UInt> {
    val nrows = v.size / ncols
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val output = newBuffer(dev, List(v.size) { 0u })
    callMlxArgSort(
        dev,
        encoder,
        kernels,
        DType.F32,
        nrows.toLong(),
        ncols.toLong(),
        BufferOffset.zeroOffset(input),
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, v.size)
}

private inline fun <reified T : Any, reified I : Any> runIndexSelect(
    embeddings: List<T>,
    shape: List<Long>,
    stride: List<Long>,
    ids: List<I>,
    dim: Int,
    name: String,
): List<T> {
    val dev = device()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val embeddingsBuffer = newBuffer(dev, embeddings)
    val idsBuffer = newBuffer(dev, ids)
    val leftSize = shape.subList(0, dim).fold(1L) { acc, d -> acc * d }
    val rightSize = shape.subList(dim + 1, shape.size).fold(1L) { acc, d -> acc * d }
    val dstEl = (ids.size.toLong() * leftSize * rightSize).toInt()
    val dstBuffer = dev.newBuffer((dstEl * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    val kernels = Kernels.new()
    callIndexSelect(
        dev,
        encoder,
        kernels,
        name,
        shape,
        ids.size.toLong(),
        dim.toLong(),
        true,
        shape,
        stride,
        BufferOffset.zeroOffset(embeddingsBuffer),
        BufferOffset.zeroOffset(idsBuffer),
        dstBuffer,
    )
    cmds.waitUntilCompleted()
    return readToVec(dstBuffer, dstEl)
}

private inline fun <reified T : Any, reified I : Any> runIndexSelectStrided(
    embeddings: List<T>,
    shape: List<Long>,
    stride: List<Long>,
    ids: List<I>,
    dim: Int,
    name: String,
): List<T> {
    val dev = device()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val embeddingsBuffer = newBuffer(dev, embeddings)
    val idsBuffer = newBuffer(dev, ids)
    val leftSize = shape.subList(0, dim).fold(1L) { acc, d -> acc * d }
    val rightSize = shape.subList(dim + 1, shape.size).fold(1L) { acc, d -> acc * d }
    val dstEl = (ids.size.toLong() * leftSize * rightSize).toInt()
    val dstBuffer = dev.newBuffer((dstEl * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    val kernels = Kernels.new()
    callIndexSelect(
        dev,
        encoder,
        kernels,
        name,
        shape,
        ids.size.toLong(),
        dim.toLong(),
        false,
        shape,
        stride,
        BufferOffset.zeroOffset(embeddingsBuffer),
        BufferOffset.zeroOffset(idsBuffer),
        dstBuffer,
    )
    cmds.waitUntilCompleted()
    return readToVec(dstBuffer, dstEl)
}

private inline fun <reified T : Any, reified U : Any> runReduce(
    v: List<T>,
    inLength: Int,
    outLength: Int,
    name: String,
): List<U> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val output = dev.newBuffer((outLength * elemByteWidth<U>()).toLong(), RESOURCE_OPTIONS)
    callReduceContiguous(
        dev,
        encoder,
        kernels,
        name,
        listOf(inLength.toLong()),
        outLength.toLong(),
        BufferOffset.zeroOffset(input),
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, outLength)
}

private inline fun <reified T : Any> runSoftmax(v: List<T>, lastDim: Int, name: String): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val input = newBuffer(dev, v)
    val output = newBuffer(dev, v)
    callLastSoftmax(
        dev,
        encoder,
        kernels,
        name,
        v.size.toLong(),
        lastDim.toLong(),
        input,
        0L,
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, v.size)
}

private fun createArray(n: Int): MutableList<Float> =
    MutableList(n) { i -> (i + 1).toFloat() }

private fun correctSum(n: Int, d: Int): List<Float> {
    var sum = 0
    val results = MutableList(d) { 0.0f }
    var i = 1
    var j = 1
    while (i <= n) {
        sum += i
        i += 1
        if (i > j * n / d) {
            results[j - 1] = sum.toFloat()
            j += 1
            sum = 0
        }
    }
    return results
}

private fun correctMax(n: Int, d: Int): List<Float> {
    val results = MutableList(d) { 0.0f }
    var i = 1
    var j = 1
    while (i <= n) {
        i += 1
        if (i > j * (n / d)) {
            results[j - 1] = (i - 1).toFloat()
            j += 1
        }
    }
    return results
}

private fun correctArgmax(arr: List<Float>, n: Int, d: Int): List<UInt> {
    var max = 0.0f
    var maxIndex = 0u
    val results = MutableList(d) { 0u }
    var i = 0
    var j = 1
    while (i <= n) {
        if (i >= (j * n / d)) {
            results[j - 1] = maxIndex
            max = 0.0f
            maxIndex = 0u
            j += 1
        }
        if (i == n) break
        if (arr[i] > max) {
            max = arr[i]
            maxIndex = i.toUInt()
        }
        i += 1
    }
    return results
}

private fun reduceSumCase(n: Int, d: Int) {
    val v = createArray(n)
    if (d == 1) {
        v.shuffle(Random(n.toLong()))
    }
    val results: List<Float> = runReduce(v, n, d, "fast_sum_f32")
    assertEquals(correctSum(n, d), approx(results, 4))
}

private fun reduceMaxCase(n: Int, d: Int) {
    val v = createArray(n)
    if (d == 1) {
        v.shuffle(Random(n.toLong() + 100L))
    }
    val results: List<Float> = runReduce(v, n, d, "fast_max_f32")
    assertEquals(correctMax(n, d), approx(results, 4))
}

private fun reduceArgmaxCase(n: Int, d: Int) {
    val v = createArray(n)
    if (d == 1) {
        v.shuffle(Random(n.toLong() + 200L))
    }
    val results: List<UInt> = runReduce(v, n, d, "fast_argmax_f32")
    assertEquals(correctArgmax(v, n, d), results)
}

private inline fun <reified I : Any, reified T : Any> runWhereCond(
    shape: List<Long>,
    cond: List<I>,
    condLayout: Pair<List<Long>, Long>,
    leftTrue: List<T>,
    leftLayout: Pair<List<Long>, Long>,
    rightFalse: List<T>,
    rightLayout: Pair<List<Long>, Long>,
    name: String,
): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val length = cond.size
    val condBuf = newBuffer(dev, cond)
    val leftBuf = newBuffer(dev, leftTrue)
    val rightBuf = newBuffer(dev, rightFalse)
    val output = dev.newBuffer((length * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    callWhereCond(
        dev,
        encoder,
        kernels,
        name,
        elemByteWidth<T>().toLong(),
        shape,
        BufferOffset(condBuf, condLayout.second),
        condLayout.first,
        true,
        BufferOffset(leftBuf, leftLayout.second),
        leftLayout.first,
        true,
        BufferOffset(rightBuf, rightLayout.second),
        rightLayout.first,
        true,
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, length)
}

private inline fun <reified T : Any> runMlxGemm(
    dtype: GemmDType,
    b: Long,
    m: Long,
    n: Long,
    k: Long,
    lhs: List<T>,
    lhsStride: List<Long>,
    lhsOffset: Long,
    rhs: List<T>,
    rhsStride: List<Long>,
    rhsOffset: Long,
): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val lhsBuf = newBuffer(dev, lhs)
    val rhsBuf = newBuffer(dev, rhs)
    val length = (b * m * n).toInt()
    val output = dev.newBuffer((length * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    callMlxGemm(
        dev,
        encoder,
        kernels,
        dtype,
        b,
        m,
        n,
        k,
        lhsStride,
        lhsOffset,
        lhsBuf,
        rhsStride,
        rhsOffset,
        rhsBuf,
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, length)
}

private inline fun <reified T : Any> runRandom(
    name: String,
    seed: ULong,
    length: Int,
    a: Float,
    b: Float,
): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val output = dev.newBuffer((length * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    val seedBytes = encodeHostDataToBytes(seed)
    val seedBuf = dev.newBufferWithData(seedBytes, 8L, RESOURCE_OPTIONS)
    if (name.startsWith("rand_uniform")) {
        callRandomUniform(dev, encoder, kernels, name, a, b, length.toLong(), seedBuf, output)
    } else {
        callRandomNormal(dev, encoder, kernels, name, a, b, length.toLong(), seedBuf, output)
    }
    cmds.waitUntilCompleted()
    return readToVec(output, length)
}

private fun calcMean(data: List<Float>): Float {
    assertTrue(data.isNotEmpty())
    return data.sum() / data.size.toFloat()
}

private fun calcStddev(data: List<Float>): Float {
    val mean = calcMean(data)
    var varianceSum = 0.0f
    for (value in data) {
        val diff = mean - value
        varianceSum += diff * diff
    }
    return sqrt(varianceSum / data.size.toFloat())
}

private inline fun <reified T : Any, reified I : Any> runScatterAdd(
    input: List<T>,
    ids: List<I>,
    shape: List<Long>,
    dim: Long,
    name: String,
): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val inputBuffer = newBuffer(dev, input)
    val idsBuffer = newBuffer(dev, ids)
    val output = dev.newBuffer((input.size * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    callScatter(
        dev,
        encoder,
        kernels,
        name,
        shape,
        shape,
        dim,
        BufferOffset.zeroOffset(inputBuffer),
        BufferOffset.zeroOffset(idsBuffer),
        BufferOffset.zeroOffset(output),
    )
    cmds.waitUntilCompleted()
    return readToVec(output, input.size)
}

private inline fun <reified T : Any, reified I : Any> runIndexAdd(
    left: List<T>,
    right: List<T>,
    indices: List<I>,
    shape: List<Long>,
    dim: Long,
    name: String,
): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val inputBuffer = newBuffer(dev, right)
    val output = newBuffer(dev, left)
    val indicesBuffer = newBuffer(dev, indices)
    callIndexAdd(
        dev,
        encoder,
        kernels,
        name,
        shape,
        shape,
        shape,
        dim,
        BufferOffset.zeroOffset(inputBuffer),
        BufferOffset.zeroOffset(indicesBuffer),
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, left.size)
}

private inline fun <reified T : Any> runPool2d(
    v: List<T>,
    wK: Long,
    hK: Long,
    wStride: Long,
    hStride: Long,
    shape: List<Long>,
    strides: List<Long>,
    name: String,
): List<T> {
    val dev = device()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val outW = (shape[2] - wK) / wStride + 1L
    val outH = (shape[3] - hK) / hStride + 1L
    val dstEl = (outW * outH * shape[0] * shape[1]).toInt()
    val input = newBuffer(dev, v)
    val output = dev.newBuffer((dstEl * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    val kernels = Kernels.new()
    callPool2d(
        dev,
        encoder,
        kernels,
        name,
        shape,
        strides,
        outW,
        outH,
        wK,
        hK,
        wStride,
        hStride,
        input,
        output,
    )
    cmds.waitUntilCompleted()
    return readToVec(output, dstEl)
}

private inline fun <reified T : Any> runConvTranspose1d(
    input: List<T>,
    inputShape: List<Long>,
    inputStride: List<Long>,
    kernel: List<T>,
    kernelShape: List<Long>,
    kernelStride: List<Long>,
    dilation: Long,
    stride: Long,
    padding: Long,
    outPadding: Long,
    name: String,
): List<T> {
    val dev = device()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val cOut = kernelShape[1]
    val kSize = kernelShape[2]
    val bSize = inputShape[0]
    val lIn = inputShape[2]
    val lOut = (lIn - 1L) * stride - 2L * padding + dilation * (kSize - 1L) + outPadding + 1L
    val dstEl = (cOut * lOut * bSize).toInt()
    val inputBuf = newBuffer(dev, input)
    val kernelBuf = newBuffer(dev, kernel)
    val outputBuf = dev.newBuffer((dstEl * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    val kernels = Kernels.new()
    callConvTranspose1d(
        dev,
        encoder,
        kernels,
        name,
        dilation,
        stride,
        padding,
        outPadding,
        cOut,
        lOut,
        bSize,
        inputShape,
        inputStride,
        kernelShape,
        kernelStride,
        inputBuf,
        0L,
        kernelBuf,
        0L,
        outputBuf,
    )
    cmds.waitUntilCompleted()
    return readToVec(outputBuf, dstEl)
}

private inline fun <reified T : Any> constantFill(name: String, len: Int, value: T): List<T> {
    val dev = device()
    val kernels = Kernels.new()
    val cmds = commands(dev)
    val encoder = cmds.commandEncoder()
    val buffer = dev.newBuffer((len * elemByteWidth<T>()).toLong(), RESOURCE_OPTIONS)
    callConstFill(dev, encoder, kernels, name, len.toLong(), buffer, value)
    cmds.waitUntilCompleted()
    return readToVec(buffer, len)
}

private inline fun <reified T : Any> test(seed: Int, name: String, convert: (Float) -> T) {
    val rng = Random(seed)
    val len = rng.nextInt(2, 16) * rng.nextInt(4, 16)
    val rawVal = 1.0f + rng.nextFloat() * 18.0f
    val value = convert(rawVal)
    val v = constantFill(name, len, value)
    assertEquals(List(len) { value }, v)
}

class Tests {
    @Test
    fun cosF32() =
        withMetalGpu {
            val v = listOf(1.0f, 2.0f, 3.0f)
            val results = run(v, UnaryContiguous.cos.FLOAT)
            val expected = v.map { cos(it) }
            assertEquals(listOf(0.5403f, -0.4161f, -0.99f), approx(results, 4))
            assertEquals(listOf(0.5403f, -0.4161f, -0.99f), approx(expected, 4))

            val vLarge = List(10_000) { 1.0f }
            val resultsLarge = run(vLarge, UnaryContiguous.cos.FLOAT)
            assertEquals(List(10_000) { 0.5403f }, approx(resultsLarge, 4))
        }

    @Test
    fun cosF32Strided() =
        withMetalGpu {
            val v = listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
            val r1 = runStrided(v, UnaryStrided.cos.FLOAT, listOf(6L), listOf(1L), 0L)
            assertEquals(listOf(0.5403f, -0.4161f, -0.99f, -0.6536f, 0.2837f, 0.9602f), approx(r1, 4))

            val r2 = runStrided(v, UnaryStrided.cos.FLOAT, listOf(3L, 2L), listOf(2L, 1L), 0L)
            assertEquals(listOf(0.5403f, -0.4161f, -0.99f, -0.6536f, 0.2837f, 0.9602f), approx(r2, 4))

            val r3 = runStrided(v, UnaryStrided.cos.FLOAT, listOf(3L, 2L), listOf(1L, 3L), 0L)
            assertEquals(listOf(0.5403f, -0.6536f, -0.4161f, 0.2837f, -0.99f, 0.9602f), approx(r3, 4))

            val vLarge = List(10_000) { 1.0f }
            val r4 = runStrided(vLarge, UnaryStrided.cos.FLOAT, listOf(2L, 5_000L), listOf(2L, 1L), 0L)
            assertEquals(List(10_000) { 0.5403f }, approx(r4, 4))
        }

    @Test
    fun cosStridedRandom() =
        withMetalGpu {
            val rng = Random(42)
            val v = List(10_000) { rng.nextFloat() }
            val results = runStrided(v, UnaryStrided.cos.FLOAT, listOf(5_000L, 2L), listOf(1L, 5_000L), 0L)
            val expected = v.map { cos(it) }
            assertEquals(approx(listOf(expected[0]), 4), approx(listOf(results[0]), 4))
            assertEquals(approx(listOf(expected[5_000]), 4), approx(listOf(results[1]), 4))
            assertEquals(approx(listOf(expected[1]), 4), approx(listOf(results[2]), 4))
            assertEquals(approx(listOf(expected[5_001]), 4), approx(listOf(results[3]), 4))
            assertEquals(approx(listOf(expected[2_500]), 4), approx(listOf(results[5_000]), 4))
        }

    @Test
    fun geluF16() =
        withMetalGpu {
            val v = listOf(-10.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 10.0f, 20.0f).map { F16.fromF32(it) }
            val expected = listOf(0.0f, -0.159f, 0.0f, 0.841f, 1.954f, 2.996f, 10.0f, 20.0f)
            val results = run(v, UnaryContiguous.gelu.HALF)
            assertEquals(expected, approxF16(results, 3))
        }

    @Test
    fun geluF32() =
        withMetalGpu {
            val v = listOf(-10.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 10.0f, 20.0f)
            val expected = listOf(0.0f, -0.159f, 0.0f, 0.841f, 1.955f, 2.996f, 10.0f, 20.0f)
            val results = run(v, UnaryContiguous.gelu.FLOAT)
            assertEquals(expected, approx(results, 3))
        }

    @Test
    fun siluF16() =
        withMetalGpu {
            val v = listOf(-10.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 10.0f, 20.0f).map { F16.fromF32(it) }
            val expected = listOf(0.0f, -0.27f, 0.0f, 0.73f, 1.76f, 2.86f, 10.0f, 20.0f)
            val results = run(v, UnaryContiguous.silu.HALF)
            assertEquals(expected, approxF16(results, 2))
        }

    @Test
    fun siluF32() =
        withMetalGpu {
            val v = listOf(-10.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 10.0f, 20.0f)
            val expected = listOf(0.0f, -0.269f, 0.0f, 0.731f, 1.762f, 2.858f, 10.0f, 20.0f)
            val results = run(v, UnaryContiguous.silu.FLOAT)
            assertEquals(expected, approx(results, 3))
        }

    @Test
    fun binaryAddF32() =
        withMetalGpu {
            val left = listOf(1.0f, 2.0f, 3.0f)
            val right = listOf(2.0f, 3.1f, 4.2f)
            val results = runBinary(left, right, "badd_f32")
            assertEquals(listOf(3.0f, 5.1f, 7.2f), approx(results, 4))
        }

    @Test
    fun binaryOpsBf16() =
        withMetalGpu(requireBfloat = true) {
            val lhs = listOf(1.1f, 2.2f, 3.3f).map { BF16.fromF32(it) }
            val rhs = listOf(4.2f, 5.5f, 6.91f).map { BF16.fromF32(it) }

            fun checkOp(opName: String, op: (Float, Float) -> Float) {
                val results = runBinary(lhs, rhs, "${opName}_bf16")
                val expected = lhs.zip(rhs) { x, y -> BF16.fromF32(op(x.toF32(), y.toF32())) }
                assertEquals(approxBf16(expected, 2), approxBf16(results, 2))
            }

            checkOp("badd") { x, y -> x + y }
            checkOp("bsub") { x, y -> x - y }
            checkOp("bmul") { x, y -> x * y }
            checkOp("bdiv") { x, y -> x / y }
            checkOp("bminimum") { x, y -> minOf(x, y) }
            checkOp("bmaximum") { x, y -> maxOf(x, y) }
        }

    @Test
    fun castF32() {
        val vF32 = listOf(1.0f, 2.0f, 3.0f)
        val vF16 = vF32.map { F16.fromF32(it) }
        val vBf16 = vF32.map { BF16.fromF32(it) }
        val vU32 = listOf(1u, 2u, 3u)
        val vU8 = listOf<UByte>(1u, 2u, 3u)
        val vI64 = listOf(1L, 2L, 3L)

        withMetalGpu {
            assertEquals(vF16, runCast<Float, F16>(vF32, "cast_f32_f16"))
            assertEquals(vU32, runCast<Float, UInt>(vF32, "cast_f32_u32"))
            assertEquals(vU8, runCast<Float, UByte>(vF32, "cast_f32_u8"))
            assertEquals(vI64, runCast<Float, Long>(vF32, "cast_f32_i64"))
        }
        withMetalGpu(requireBfloat = true) {
            assertEquals(vBf16, runCast<Float, BF16>(vF32, "cast_f32_bf16"))
        }
    }

    @Test
    fun castF16() {
        val vF32 = listOf(1.0f, 2.0f, 3.0f)
        val vF16 = vF32.map { F16.fromF32(it) }
        val vBf16 = vF32.map { BF16.fromF32(it) }
        val vU32 = listOf(1u, 2u, 3u)
        val vU8 = listOf<UByte>(1u, 2u, 3u)
        val vI64 = listOf(1L, 2L, 3L)

        withMetalGpu {
            assertEquals(vF32, runCast<F16, Float>(vF16, "cast_f16_f32"))
            assertEquals(vU32, runCast<F16, UInt>(vF16, "cast_f16_u32"))
            assertEquals(vU8, runCast<F16, UByte>(vF16, "cast_f16_u8"))
            assertEquals(vI64, runCast<F16, Long>(vF16, "cast_f16_i64"))
        }
        withMetalGpu(requireBfloat = true) {
            assertEquals(vBf16, runCast<F16, BF16>(vF16, "cast_f16_bf16"))
        }
    }

    @Test
    fun castBf16() =
        withMetalGpu(requireBfloat = true) {
            val vF32 = listOf(1.0f, 2.0f, 3.0f)
            val vF16 = vF32.map { F16.fromF32(it) }
            val vBf16 = vF32.map { BF16.fromF32(it) }
            val vU32 = listOf(1u, 2u, 3u)
            val vU8 = listOf<UByte>(1u, 2u, 3u)
            val vI64 = listOf(1L, 2L, 3L)

            assertEquals(vF32, runCast<BF16, Float>(vBf16, "cast_bf16_f32"))
            assertEquals(vF16, runCast<BF16, F16>(vBf16, "cast_bf16_f16"))
            assertEquals(vU32, runCast<BF16, UInt>(vBf16, "cast_bf16_u32"))
            assertEquals(vU8, runCast<BF16, UByte>(vBf16, "cast_bf16_u8"))
            assertEquals(vI64, runCast<BF16, Long>(vBf16, "cast_bf16_i64"))
        }

    @Test
    fun castU32() {
        val vF32 = listOf(1.0f, 2.0f, 3.0f)
        val vF16 = vF32.map { F16.fromF32(it) }
        val vBf16 = vF32.map { BF16.fromF32(it) }
        val vU32 = listOf(1u, 2u, 3u)
        val vU8 = listOf<UByte>(1u, 2u, 3u)
        val vI64 = listOf(1L, 2L, 3L)

        withMetalGpu {
            assertEquals(vF32, runCast<UInt, Float>(vU32, "cast_u32_f32"))
            assertEquals(vF16, runCast<UInt, F16>(vU32, "cast_u32_f16"))
            assertEquals(vU8, runCast<UInt, UByte>(vU32, "cast_u32_u8"))
            assertEquals(vI64, runCast<UInt, Long>(vU32, "cast_u32_i64"))
        }
        withMetalGpu(requireBfloat = true) {
            assertEquals(vBf16, runCast<UInt, BF16>(vU32, "cast_u32_bf16"))
        }
    }

    @Test
    fun castU8() {
        val vF32 = listOf(1.0f, 2.0f, 3.0f)
        val vF16 = vF32.map { F16.fromF32(it) }
        val vBf16 = vF32.map { BF16.fromF32(it) }
        val vU32 = listOf(1u, 2u, 3u)
        val vU8 = listOf<UByte>(1u, 2u, 3u)
        val vI64 = listOf(1L, 2L, 3L)

        withMetalGpu {
            assertEquals(vF32, runCast<UByte, Float>(vU8, "cast_u8_f32"))
            assertEquals(vF16, runCast<UByte, F16>(vU8, "cast_u8_f16"))
            assertEquals(vU32, runCast<UByte, UInt>(vU8, "cast_u8_u32"))
            assertEquals(vI64, runCast<UByte, Long>(vU8, "cast_u8_i64"))
        }
        withMetalGpu(requireBfloat = true) {
            assertEquals(vBf16, runCast<UByte, BF16>(vU8, "cast_u8_bf16"))
        }
    }

    @Test
    fun castI64() {
        val vF32 = listOf(1.0f, 2.0f, 3.0f)
        val vF16 = vF32.map { F16.fromF32(it) }
        val vBf16 = vF32.map { BF16.fromF32(it) }
        val vU32 = listOf(1u, 2u, 3u)
        val vU8 = listOf<UByte>(1u, 2u, 3u)
        val vI64 = listOf(1L, 2L, 3L)

        withMetalGpu {
            assertEquals(vF32, runCast<Long, Float>(vI64, "cast_i64_f32"))
            assertEquals(vF16, runCast<Long, F16>(vI64, "cast_i64_f16"))
            assertEquals(vU32, runCast<Long, UInt>(vI64, "cast_i64_u32"))
            assertEquals(vU8, runCast<Long, UByte>(vI64, "cast_i64_u8"))
        }
        withMetalGpu(requireBfloat = true) {
            assertEquals(vBf16, runCast<Long, BF16>(vI64, "cast_i64_bf16"))
        }
    }

    @Test
    fun affine() =
        withMetalGpu {
            val input = listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f)
            val result = runAffine(input, 1.5, 1.1)
            assertEquals(listOf(2.6f, 4.1f, 5.6f, 7.1f, 8.6f, 10.1f, 11.6f, 13.1f), approx(result, 4))

            val large = List(40_000) { 1.0f }
            val largeResult = runAffine(large, 1.5, 1.1)
            assertEquals(List(40_000) { 2.6f }, approx(largeResult, 4))
        }

    @Test
    fun affineStrided() =
        withMetalGpu {
            val input = listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f)
            val result = runAffineStrided(input, listOf(4L), listOf(2L), 1.5, 1.1)
            assertEquals(listOf(2.6f, 5.6f, 8.6f, 11.6f), approx(result, 4))
        }

    @Test
    fun mlxSort() =
        withMetalGpu {
            val inputAsc = List(8) { it.toFloat() }
            assertEquals(listOf(0u, 1u, 2u, 3u, 0u, 1u, 2u, 3u), runMlxSort(inputAsc, 4))

            val inputDesc = List(8) { (7 - it).toFloat() }
            assertEquals(listOf(3u, 2u, 1u, 0u, 3u, 2u, 1u, 0u), runMlxSort(inputDesc, 4))

            val input1000 = List(1000) { (999 - it).toFloat() }
            val result1000 = runMlxSort(input1000, 200)
            val expected200 = List(200) { (199 - it).toUInt() }
            for (chunk in 0 until 5) {
                assertEquals(expected200, result1000.subList(chunk * 200, (chunk + 1) * 200))
            }

            // Multi-block sort (ncols = 16000 > 4096)
            val ncols = 16_000
            val rng = Random(299_792_458L)
            val multiInput =
                List(ncols * 4) { idx ->
                    val u1 = rng.nextDouble(1e-7, 1.0)
                    val u2 = rng.nextDouble(0.0, 2.0 * 3.141592653589793)
                    (sqrt(-2.0 * ln(u1)) * cos(u2)).toFloat() + idx.toFloat() * 1e-7f
                }
            val multiResult = runMlxSort(multiInput, ncols)
            for (row in 0 until 4) {
                val slice = multiInput.subList(row * ncols, (row + 1) * ncols)
                val gpuRow = multiResult.subList(row * ncols, (row + 1) * ncols)
                val cpuPerm =
                    (0 until ncols)
                        .sortedWith(compareBy<Int> { slice[it] }.thenBy { it })
                        .map { it.toUInt() }
                assertEquals(cpuPerm, gpuRow)
            }
        }

    @Test
    fun indexSelect() =
        withMetalGpu {
            val embedding = List(10) { (it + 1).toFloat() }
            val r1 = runIndexSelect(embedding, listOf(5L, 2L), listOf(2L, 1L), listOf(0u, 4u, 2u), 0, "is_u32_f32")
            assertEquals(listOf(1.0f, 2.0f, 9.0f, 10.0f, 5.0f, 6.0f), r1)

            val r2 = runIndexSelect(embedding, listOf(2L, 5L), listOf(1L, 2L), listOf(0u, 1u, 0u), 0, "is_u32_f32")
            assertEquals(
                listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f),
                r2,
            )
        }

    @Test
    fun indexSelectStrided() =
        withMetalGpu {
            val embedding = List(16) { it.toFloat() }
            val r = runIndexSelectStrided(embedding, listOf(2L, 2L), listOf(2L, 4L), listOf(0u), 0, "is_u32_f32")
            assertEquals(listOf(0.0f, 4.0f), r)
        }

    @Test
    fun indexSelectF16() =
        withMetalGpu {
            val embedding = List(10) { F16.fromF32((it + 1).toFloat()) }
            val r = runIndexSelect(embedding, listOf(5L, 2L), listOf(2L, 1L), listOf(0u, 4u, 2u), 0, "is_u32_f16")
            assertEquals(listOf(1.0f, 2.0f, 9.0f, 10.0f, 5.0f, 6.0f), approxF16(r, 4))
        }

    @Test
    fun indexSelectIsU32Bf16() =
        withMetalGpu(requireBfloat = true) {
            val embedding = List(10) { BF16.fromF32((it + 1).toFloat()) }
            val r = runIndexSelect(embedding, listOf(5L, 2L), listOf(2L, 1L), listOf(0u, 4u, 2u), 0, "is_u32_bf16")
            assertEquals(listOf(1.0f, 2.0f, 9.0f, 10.0f, 5.0f, 6.0f), approxBf16(r, 4))
        }

    @Test
    fun indexSelectIsU8Bf16() =
        withMetalGpu(requireBfloat = true) {
            val embedding = List(10) { BF16.fromF32((it + 1).toFloat()) }
            val r =
                runIndexSelect(
                    embedding,
                    listOf(5L, 2L),
                    listOf(2L, 1L),
                    listOf<UByte>(0u, 4u, 2u),
                    0,
                    "is_u8_bf16",
                )
            assertEquals(listOf(1.0f, 2.0f, 9.0f, 10.0f, 5.0f, 6.0f), approxBf16(r, 4))
        }

    @Test
    fun indexSelectIsU32I64() =
        withMetalGpu {
            val embedding = List(10) { (it + 1).toLong() }
            val r = runIndexSelect(embedding, listOf(5L, 2L), listOf(2L, 1L), listOf(0u, 4u, 2u), 0, "is_u32_i64")
            assertEquals(listOf(1L, 2L, 9L, 10L, 5L, 6L), r)
        }

    @Test
    fun indexSelectIsU8I64() =
        withMetalGpu {
            val embedding = List(10) { (it + 1).toLong() }
            val r =
                runIndexSelect(
                    embedding,
                    listOf(5L, 2L),
                    listOf(2L, 1L),
                    listOf<UByte>(0u, 4u, 2u),
                    0,
                    "is_u8_i64",
                )
            assertEquals(listOf(1L, 2L, 9L, 10L, 5L, 6L), r)
        }

    @Test
    fun indexSelectIsI64I64() =
        withMetalGpu {
            val embedding = List(10) { (it + 1).toLong() }
            val r = runIndexSelect(embedding, listOf(5L, 2L), listOf(2L, 1L), listOf(0L, 4L, 2L), 0, "is_i64_i64")
            assertEquals(listOf(1L, 2L, 9L, 10L, 5L, 6L), r)
        }

    @Test
    fun indexSelectDim1() =
        withMetalGpu {
            val embedding = List(10) { (it + 1).toFloat() }
            val r = runIndexSelect(embedding, listOf(5L, 2L), listOf(2L, 1L), listOf(0u, 1u, 0u), 1, "is_u32_f32")
            assertEquals(
                listOf(1.0f, 2.0f, 1.0f, 3.0f, 4.0f, 3.0f, 5.0f, 6.0f, 5.0f, 7.0f, 8.0f, 7.0f, 9.0f, 10.0f, 9.0f),
                r,
            )
        }

    @Test
    fun cosF16() =
        withMetalGpu {
            val v = listOf(1.0f, 2.0f, 3.0f).map { F16.fromF32(it) }
            val results = run(v, UnaryContiguous.cos.HALF)
            assertEquals(listOf(0.54f, -0.42f, -0.99f), approxF16(results, 2))
        }

    @Test
    fun reduceSum1() =
        withMetalGpu {
            for (n in listOf(9, 6, 10, 64, 128, 256, 512, 1024, 2048, 4096)) {
                reduceSumCase(n, 1)
            }
        }

    @Test
    fun reduceSum2() =
        withMetalGpu {
            for (n in listOf(6, 10, 64, 128, 256, 512, 1024, 2048, 4096)) {
                reduceSumCase(n, 2)
            }
        }

    @Test
    fun reduceMax() =
        withMetalGpu {
            for (n in listOf(6, 9, 10, 64, 128, 256, 512, 1024, 2048, 4096)) {
                reduceMaxCase(n, 1)
            }
            for (d in listOf(2, 3)) {
                for (n in listOf(6, 10, 64, 128, 256, 512, 1024, 2048, 4096)) {
                    reduceMaxCase(n, d)
                }
            }
        }

    @Test
    fun reduceArgmax() =
        withMetalGpu {
            for (n in listOf(6, 9, 10, 64, 128, 256, 512, 1024, 2048)) {
                reduceArgmaxCase(n, 1)
            }
        }

    @Test
    fun reduceArgmax2() =
        withMetalGpu {
            for (n in listOf(6, 10, 64, 128, 256, 512, 1024, 2048, 4096)) {
                reduceArgmaxCase(n, 2)
            }
        }

    @Test
    fun softmax() {
        val v1 = listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
        withMetalGpu {
            assertEquals(
                listOf(0.0043f, 0.0116f, 0.0315f, 0.0858f, 0.2331f, 0.6337f),
                approx(runSoftmax(v1, 6, "softmax_f32"), 4),
            )

            val lastDim = 4096
            val n = 200
            val vLarge = MutableList(n * lastDim) { 0.0f }
            for (i in 0 until n) {
                vLarge[i * lastDim] = 20.0f
            }
            val rLarge = approx(runSoftmax(vLarge, lastDim, "softmax_f32"), 4)
            assertEquals(n, rLarge.sumOf { rustRound(it).toInt() })
            assertEquals(1.0f, rLarge[0])
            assertEquals(0.0f, rLarge[1])
            assertEquals(1.0f, rLarge[lastDim])
            assertEquals(1.0f, rLarge[2 * lastDim])

            val v2 = listOf(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f)
            assertEquals(
                listOf(0.0043f, 0.0116f, 0.0315f, 0.0858f, 0.2331f, 0.6337f),
                approx(runSoftmax(v2, 6, "softmax_f32"), 4),
            )

            assertEquals(
                listOf(0.0900f, 0.2447f, 0.6652f, 0.0900f, 0.2447f, 0.6652f),
                approx(runSoftmax(v1, 3, "softmax_f32"), 4),
            )

            val vF16 = v1.map { F16.fromF32(it) }
            assertEquals(
                listOf(0.0043f, 0.0116f, 0.0315f, 0.0858f, 0.2332f, 0.6338f),
                approxF16(runSoftmax(vF16, 6, "softmax_f16"), 4),
            )
        }

        withMetalGpu(requireBfloat = true) {
            val vBf16 = v1.map { BF16.fromF32(it) }
            assertEquals(
                listOf(0.0043f, 0.0116f, 0.0315f, 0.0859f, 0.2324f, 0.6328f),
                approxBf16(runSoftmax(vBf16, 6, "softmax_bf16"), 4),
            )
        }
    }

    @Test
    fun whereCond() =
        withMetalGpu {
            val cond = listOf<UByte>(0u, 1u, 0u, 0u, 1u, 1u)
            val leftTrue = listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
            val rightFalse = listOf(-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f)
            val layout = Pair(listOf(1L), 0L)
            val results = runWhereCond(listOf(6L), cond, layout, leftTrue, layout, rightFalse, layout, "where_u8_f32")
            assertEquals(listOf(-1.0f, 2.0f, -3.0f, -4.0f, 5.0f, 6.0f), approx(results, 4))
        }

    @Test
    fun whereCondU32F32() =
        withMetalGpu {
            val cond = listOf(0u, 1u, 0u, 0u, 1u, 1u)
            val leftTrue = listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
            val rightFalse = listOf(-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f)
            val layout = Pair(listOf(1L), 0L)
            val results = runWhereCond(listOf(6L), cond, layout, leftTrue, layout, rightFalse, layout, "where_u32_f32")
            assertEquals(listOf(-1.0f, 2.0f, -3.0f, -4.0f, 5.0f, 6.0f), approx(results, 4))
        }

    @Test
    fun mlxGemm() {
        withMetalGpu {
            run {
                val b = 1L
                val m = 2L
                val n = 4L
                val k = 3L
                val lhs = List((b * m * k).toInt()) { it.toFloat() }
                val rhs = List((b * n * k).toInt()) { it.toFloat() }
                val r = runMlxGemm(GemmDType.F32, b, m, n, k, lhs, listOf(m * k, k, 1L), 0L, rhs, listOf(n * k, n, 1L), 0L)
                assertEquals(listOf(20.0f, 23.0f, 26.0f, 29.0f, 56.0f, 68.0f, 80.0f, 92.0f), approx(r, 4))
            }

            run {
                val b = 2L
                val m = 2L
                val n = 4L
                val k = 3L
                val lhs = List((b * m * k).toInt()) { it.toFloat() }
                val rhs = List((b * n * k).toInt()) { it.toFloat() }
                val r = runMlxGemm(GemmDType.F32, b, m, n, k, lhs, listOf(m * k, k, 1L), 0L, rhs, listOf(n * k, n, 1L), 0L)
                assertEquals(
                    listOf(
                        20.0f,
                        23.0f,
                        26.0f,
                        29.0f,
                        56.0f,
                        68.0f,
                        80.0f,
                        92.0f,
                        344.0f,
                        365.0f,
                        386.0f,
                        407.0f,
                        488.0f,
                        518.0f,
                        548.0f,
                        578.0f,
                    ),
                    approx(r, 4),
                )

                // Offset test: batch=1, rhs byte offset = 12 * 4
                val rOff =
                    runMlxGemm(
                        GemmDType.F32,
                        1L,
                        m,
                        n,
                        k,
                        lhs,
                        listOf(m * k, k, 1L),
                        0L,
                        rhs,
                        listOf(n * k, n, 1L),
                        12L * 4L,
                    )
                assertEquals(listOf(56.0f, 59.0f, 62.0f, 65.0f, 200.0f, 212.0f, 224.0f, 236.0f), approx(rOff, 4))
            }

            run {
                val b = 1L
                val m = 2L
                val n = 4L
                val k = 3L
                val lhs = List((b * m * k).toInt()) { F16.fromF32(it.toFloat()) }
                val rhs = List((b * n * k).toInt()) { F16.fromF32(it.toFloat()) }
                val r = runMlxGemm(GemmDType.F16, b, m, n, k, lhs, listOf(m * k, k, 1L), 0L, rhs, listOf(n * k, n, 1L), 0L)
                assertEquals(listOf(20.0f, 23.0f, 26.0f, 29.0f, 56.0f, 68.0f, 80.0f, 92.0f), approxF16(r, 4))
            }

            // GEMV (m = 1)
            run {
                val lhs = listOf(1.0f, 2.0f, 3.0f)
                val rhs = List(12) { it.toFloat() }
                val r = runMlxGemm(GemmDType.F32, 1L, 1L, 4L, 3L, lhs, listOf(3L, 1L), 0L, rhs, listOf(4L, 1L), 0L)
                assertEquals(listOf(32.0f, 38.0f, 44.0f, 50.0f), approx(r, 4))
            }
        }

        withMetalGpu(requireBfloat = true) {
            val b = 1L
            val m = 2L
            val n = 4L
            val k = 3L
            val lhs = List((b * m * k).toInt()) { BF16.fromF32(it.toFloat()) }
            val rhs = List((b * n * k).toInt()) { BF16.fromF32(it.toFloat()) }
            val r = runMlxGemm(GemmDType.BF16, b, m, n, k, lhs, listOf(m * k, k, 1L), 0L, rhs, listOf(n * k, n, 1L), 0L)
            assertEquals(listOf(20.0f, 23.0f, 26.0f, 29.0f, 56.0f, 68.0f, 80.0f, 92.0f), approxBf16(r, 4))
        }

        val tile = selectTileConfig(GemmDType.F32, 16L, 16L, 16L, 1L, false, false, MetalDeviceType.Medium)
        assertNotNull(tile)
        val (effB, effM, collapsed) =
            checkBatchCollapse(2L, 16L, 16L, false, listOf(256L, 16L, 1L), listOf(0L, 16L, 1L))
        assertEquals(1L, effB)
        assertEquals(32L, effM)
        assertTrue(collapsed)
        assertFalse(shouldUseSplitK(2L, 16L, 16L, 16L))
    }

    @Test
    fun random() {
        val length = 1024 * 10
        val seed = 299_792_458uL
        val min = -30.0f
        val max = 30.0f
        val mean = 100.0f
        val stddev = 50.0f

        withMetalGpu {
            val uF32: List<Float> = runRandom("rand_uniform_f32", seed, length, min, max)
            assertTrue(uF32.all { it in min..max })
            assertTrue(calcMean(uF32) in -1.0f..1.0f)
            val nF32: List<Float> = runRandom("rand_normal_f32", seed, length, mean, stddev)
            assertTrue(abs(calcMean(nF32) - mean) < mean / 10.0f)
            assertTrue(abs(calcStddev(nF32) - stddev) < stddev / 10.0f)

            val uF16 = runRandom<F16>("rand_uniform_f16", seed, length, min, max).map { it.toF32() }
            assertTrue(uF16.all { it in min..max })
            assertTrue(calcMean(uF16) in -1.0f..1.0f)
            val nF16 = runRandom<F16>("rand_normal_f16", seed, length, mean, stddev).map { it.toF32() }
            assertTrue(abs(calcMean(nF16) - mean) < mean / 10.0f)
            assertTrue(abs(calcStddev(nF16) - stddev) < stddev / 10.0f)

            val dev = device()
            val cmds = commands(dev)
            val kernels = Kernels.new()
            val seedBuf = dev.newBuffer(8L, RESOURCE_OPTIONS)
            val outBuf = dev.newBuffer(64L, RESOURCE_OPTIONS)
            assertMetalKernelError<MetalKernelError.LoadLibraryError> {
                callRandomUniform(dev, cmds.commandEncoder(), kernels, "rand_uniform_f32", 2.0f, 1.0f, 16L, seedBuf, outBuf)
            }
        }

        withMetalGpu(requireBfloat = true) {
            val uBf16 = runRandom<BF16>("rand_uniform_bf16", seed, length, min, max).map { it.toF32() }
            assertTrue(uBf16.all { it in min..max })
            assertTrue(calcMean(uBf16) in -1.0f..1.0f)
            val nBf16 = runRandom<BF16>("rand_normal_bf16", seed, length, mean, stddev).map { it.toF32() }
            assertTrue(abs(calcMean(nBf16) - mean) < mean / 10.0f)
            assertTrue(abs(calcStddev(nBf16) - stddev) < stddev / 10.0f)
        }
    }

    @Test
    fun scatterAdd() {
        val idsU8 = listOf<UByte>(0u, 0u, 1u, 0u, 2u, 2u, 3u, 3u)
        val idsU32 = listOf(0u, 0u, 1u, 0u, 2u, 2u, 3u, 3u)
        val idsI64 = listOf(0L, 0L, 1L, 0L, 2L, 2L, 3L, 3L)

        val inputF32 = listOf(5.0f, 1.0f, 7.0f, 2.0f, 3.0f, 2.0f, 1.0f, 3.0f)
        val inputF16 = inputF32.map { F16.fromF32(it) }
        val inputBf16 = inputF32.map { BF16.fromF32(it) }

        val outDim1F32 = listOf(8.0f, 7.0f, 5.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f)
        val outDim2F32 = listOf(5.0f, 3.0f, 7.0f, 0.0f, 3.0f, 2.0f, 1.0f, 3.0f)

        withMetalGpu {
            for ((shape, expectedF32) in listOf(listOf(8L) to outDim1F32, listOf(4L, 2L) to outDim2F32)) {
                assertEquals(expectedF32, runScatterAdd(inputF32, idsU8, shape, 0L, "sa_u8_f32"))
                assertEquals(expectedF32, runScatterAdd(inputF32, idsU32, shape, 0L, "sa_u32_f32"))
                assertEquals(expectedF32, runScatterAdd(inputF32, idsI64, shape, 0L, "sa_i64_f32"))

                val expectedF16 = expectedF32.map { F16.fromF32(it) }
                assertEquals(expectedF16, runScatterAdd(inputF16, idsU8, shape, 0L, "sa_u8_f16"))
                assertEquals(expectedF16, runScatterAdd(inputF16, idsU32, shape, 0L, "sa_u32_f16"))
                assertEquals(expectedF16, runScatterAdd(inputF16, idsI64, shape, 0L, "sa_i64_f16"))
            }
        }

        withMetalGpu(requireBfloat = true) {
            for ((shape, expectedF32) in listOf(listOf(8L) to outDim1F32, listOf(4L, 2L) to outDim2F32)) {
                val expectedBf16 = expectedF32.map { BF16.fromF32(it) }
                assertEquals(expectedBf16, runScatterAdd(inputBf16, idsU8, shape, 0L, "sa_u8_bf16"))
                assertEquals(expectedBf16, runScatterAdd(inputBf16, idsU32, shape, 0L, "sa_u32_bf16"))
                assertEquals(expectedBf16, runScatterAdd(inputBf16, idsI64, shape, 0L, "sa_i64_bf16"))
            }
        }
    }

    @Test
    fun indexAdd() {
        val left = listOf(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f)
        val right = List(6) { 1.0f }
        val indicesU32 = listOf(0u, 1u, 0u, 1u, 0u, 1u)
        val indicesU8 = indicesU32.map { it.toUByte() }
        val indicesI64 = indicesU32.map { it.toLong() }
        val shape = listOf(6L)
        val expected = listOf(4.0f, 5.0f, 3.0f, 4.0f, 5.0f, 6.0f)

        withMetalGpu {
            assertEquals(expected, runIndexAdd(left, right, indicesU32, shape, 0L, "ia_u32_f32"))
            assertEquals(expected, runIndexAdd(left, right, indicesU8, shape, 0L, "ia_u8_f32"))
            assertEquals(expected, runIndexAdd(left, right, indicesI64, shape, 0L, "ia_i64_f32"))

            val leftF16 = left.map { F16.fromF32(it) }
            val rightF16 = right.map { F16.fromF32(it) }
            assertEquals(expected, approxF16(runIndexAdd(leftF16, rightF16, indicesU32, shape, 0L, "ia_u32_f16"), 4))
            assertEquals(expected, approxF16(runIndexAdd(leftF16, rightF16, indicesU8, shape, 0L, "ia_u8_f16"), 4))
            assertEquals(expected, approxF16(runIndexAdd(leftF16, rightF16, indicesI64, shape, 0L, "ia_i64_f16"), 4))
        }

        withMetalGpu(requireBfloat = true) {
            val leftBf16 = left.map { BF16.fromF32(it) }
            val rightBf16 = right.map { BF16.fromF32(it) }
            assertEquals(expected, approxBf16(runIndexAdd(leftBf16, rightBf16, indicesU32, shape, 0L, "ia_u32_bf16"), 4))
            assertEquals(expected, approxBf16(runIndexAdd(leftBf16, rightBf16, indicesU8, shape, 0L, "ia_u8_bf16"), 4))
            assertEquals(expected, approxBf16(runIndexAdd(leftBf16, rightBf16, indicesI64, shape, 0L, "ia_i64_bf16"), 4))
        }
    }

    @Test
    fun maxPool2dF32() =
        withMetalGpu {
            val v = List(16) { it.toFloat() }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(5.0f, 6.0f, 7.0f, 9.0f, 10.0f, 11.0f, 13.0f, 14.0f, 15.0f),
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "max_pool2d_f32"),
            )
            assertEquals(
                listOf(5.0f, 7.0f, 13.0f, 15.0f),
                runPool2d(v, 2L, 2L, 2L, 2L, shape, strides, "max_pool2d_f32"),
            )
        }

    @Test
    fun maxPool2dF16() =
        withMetalGpu {
            val v = List(16) { F16.fromF32(it.toFloat()) }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(5.0f, 6.0f, 7.0f, 9.0f, 10.0f, 11.0f, 13.0f, 14.0f, 15.0f).map { F16.fromF32(it) },
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "max_pool2d_f16"),
            )
            assertEquals(
                listOf(5.0f, 7.0f, 13.0f, 15.0f).map { F16.fromF32(it) },
                runPool2d(v, 2L, 2L, 2L, 2L, shape, strides, "max_pool2d_f16"),
            )
        }

    @Test
    fun maxPool2dBf16() =
        withMetalGpu(requireBfloat = true) {
            val v = List(16) { BF16.fromF32(it.toFloat()) }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(5.0f, 6.0f, 7.0f, 9.0f, 10.0f, 11.0f, 13.0f, 14.0f, 15.0f).map { BF16.fromF32(it) },
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "max_pool2d_bf16"),
            )
            assertEquals(
                listOf(5.0f, 7.0f, 13.0f, 15.0f).map { BF16.fromF32(it) },
                runPool2d(v, 2L, 2L, 2L, 2L, shape, strides, "max_pool2d_bf16"),
            )
        }

    @Test
    fun maxPool2dU8() =
        withMetalGpu {
            val v = List(16) { it.toUByte() }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf<UByte>(5u, 6u, 7u, 9u, 10u, 11u, 13u, 14u, 15u),
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "max_pool2d_u8"),
            )
            assertEquals(
                listOf<UByte>(5u, 7u, 13u, 15u),
                runPool2d(v, 2L, 2L, 2L, 2L, shape, strides, "max_pool2d_u8"),
            )
        }

    @Test
    fun maxPool2dU32() =
        withMetalGpu {
            val v = List(16) { it.toUInt() }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(5u, 6u, 7u, 9u, 10u, 11u, 13u, 14u, 15u),
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "max_pool2d_u32"),
            )
            assertEquals(
                listOf(5u, 7u, 13u, 15u),
                runPool2d(v, 2L, 2L, 2L, 2L, shape, strides, "max_pool2d_u32"),
            )
        }

    @Test
    fun avgPool2dF32() =
        withMetalGpu {
            val v = List(16) { it.toFloat() }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(2.5f, 3.5f, 4.5f, 6.5f, 7.5f, 8.5f, 10.5f, 11.5f, 12.5f),
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "avg_pool2d_f32"),
            )
        }

    @Test
    fun avgPool2dF16() =
        withMetalGpu {
            val v = List(16) { F16.fromF32(it.toFloat()) }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(2.5f, 3.5f, 4.5f, 6.5f, 7.5f, 8.5f, 10.5f, 11.5f, 12.5f).map { F16.fromF32(it) },
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "avg_pool2d_f16"),
            )
        }

    @Test
    fun avgPool2dBf16() =
        withMetalGpu(requireBfloat = true) {
            val v = List(16) { BF16.fromF32(it.toFloat()) }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(2.5f, 3.5f, 4.5f, 6.5f, 7.5f, 8.5f, 10.5f, 11.5f, 12.5f).map { BF16.fromF32(it) },
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "avg_pool2d_bf16"),
            )
        }

    @Test
    fun avgPool2dU8() =
        withMetalGpu {
            val v = List(16) { it.toUByte() }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf<UByte>(2u, 3u, 4u, 6u, 7u, 8u, 10u, 11u, 12u),
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "avg_pool2d_u8"),
            )
        }

    @Test
    fun avgPool2dU32() =
        withMetalGpu {
            val v = List(16) { it.toUInt() }
            val shape = listOf(1L, 1L, 4L, 4L)
            val strides = listOf(16L, 16L, 4L, 1L)
            assertEquals(
                listOf(2u, 3u, 4u, 6u, 7u, 8u, 10u, 11u, 12u),
                runPool2d(v, 2L, 2L, 1L, 1L, shape, strides, "avg_pool2d_u32"),
            )
        }

    @Test
    fun convTranspose1dF32() =
        withMetalGpu {
            val input = listOf(1.0f, 2.0f, 3.0f, 4.0f)
            val kernel = listOf(1.0f, 2.0f, 3.0f, 4.0f)
            val r =
                runConvTranspose1d(
                    input,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    kernel,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    1L,
                    1L,
                    0L,
                    0L,
                    "conv_transpose1d_f32",
                )
            assertEquals(listOf(1.0f, 4.0f, 10.0f, 20.0f, 25.0f, 24.0f, 16.0f), r)
        }

    @Test
    fun convTranspose1dF16() =
        withMetalGpu {
            val input = listOf(1.0f, 2.0f, 3.0f, 4.0f).map { F16.fromF32(it) }
            val kernel = listOf(1.0f, 2.0f, 3.0f, 4.0f).map { F16.fromF32(it) }
            val r =
                runConvTranspose1d(
                    input,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    kernel,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    1L,
                    1L,
                    0L,
                    0L,
                    "conv_transpose1d_f16",
                )
            assertEquals(listOf(1.0f, 4.0f, 10.0f, 20.0f, 25.0f, 24.0f, 16.0f).map { F16.fromF32(it) }, r)
        }

    @Test
    fun convTranspose1dBf16() =
        withMetalGpu(requireBfloat = true) {
            val input = listOf(1.0f, 2.0f, 3.0f, 4.0f).map { BF16.fromF32(it) }
            val kernel = listOf(1.0f, 2.0f, 3.0f, 4.0f).map { BF16.fromF32(it) }
            val r =
                runConvTranspose1d(
                    input,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    kernel,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    1L,
                    1L,
                    0L,
                    0L,
                    "conv_transpose1d_bf16",
                )
            assertEquals(listOf(1.0f, 4.0f, 10.0f, 20.0f, 25.0f, 24.0f, 16.0f).map { BF16.fromF32(it) }, r)
        }

    @Test
    fun convTranspose1dU8() =
        withMetalGpu {
            val input = listOf<UByte>(1u, 2u, 3u, 4u)
            val kernel = listOf<UByte>(1u, 2u, 3u, 4u)
            val r =
                runConvTranspose1d(
                    input,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    kernel,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    1L,
                    1L,
                    0L,
                    0L,
                    "conv_transpose1d_u8",
                )
            assertEquals(listOf<UByte>(1u, 4u, 10u, 20u, 25u, 24u, 16u), r)
        }

    @Test
    fun convTranspose1dU32() =
        withMetalGpu {
            val input = listOf(1u, 2u, 3u, 4u)
            val kernel = listOf(1u, 2u, 3u, 4u)
            val r =
                runConvTranspose1d(
                    input,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    kernel,
                    listOf(1L, 1L, 4L),
                    listOf(4L, 4L, 1L),
                    1L,
                    1L,
                    0L,
                    0L,
                    "conv_transpose1d_u32",
                )
            assertEquals(listOf(1u, 4u, 10u, 20u, 25u, 24u, 16u), r)
        }

    @Test
    fun constFill() {
        withMetalGpu {
            test(1, "fill_u8") { it.toInt().toUByte() }
            test(2, "fill_u32") { it.toUInt() }
            test(3, "fill_i64") { it.toLong() }
            test(4, "fill_f16") { F16.fromF32(it) }
            test(6, "fill_f32") { it }
        }
        withMetalGpu(requireBfloat = true) {
            test(5, "fill_bf16") { BF16.fromF32(it) }
        }
    }

    @Test
    fun commandsCreationAndEncoder() =
        withMetalGpu {
            val dev = device()
            val queue = dev.newCommandQueue()
            val residencySet = ResidencySet.new(dev)
            val cmds = Commands.new(queue, residencySet)
            val encoder = cmds.commandEncoder()
            assertNotNull(encoder)
            cmds.drop()
        }

    @Test
    fun commandsConcurrentAcquisition() =
        withMetalGpu {
            platformSetEnv("CANDLE_METAL_COMPUTE_PER_BUFFER", "2")
            try {
                val dev = device()
                val queue = dev.newCommandQueue()
                val residencySet = ResidencySet.new(dev)
                val cmds = Commands.new(queue, residencySet)
                runBlocking(Dispatchers.Default) {
                    val jobs =
                        List(16) {
                            async {
                                val enc = cmds.commandEncoder()
                                assertNotNull(enc)
                            }
                        }
                    jobs.awaitAll()
                }
                cmds.waitUntilCompleted()
            } finally {
                platformSetEnv("CANDLE_METAL_COMPUTE_PER_BUFFER", "50")
            }
        }

    @Test
    fun sdpaQuantizedNormsConvAndBlitExecution() =
        withMetalGpu {
            val dev = device()
            val cmds = commands(dev)
            val kernels = Kernels.new()

            // 1. SDPA full + vector + 2-pass on [1, 2, 4, 32] with uniform V = 2.5f -> attention output == 2.5f
            val qElems = 1 * 2 * 4 * 32
            val qBuf = newBuffer(dev, List(qElems) { 0.25f })
            val kBuf = newBuffer(dev, List(qElems) { 0.25f })
            val vBuf = newBuffer(dev, List(qElems) { 2.5f })
            val sdpaOut = dev.newBuffer((qElems * 4).toLong(), RESOURCE_OPTIONS)
            callSdpaFull(
                dev,
                cmds.commandEncoder(),
                kernels,
                0L,
                listOf(1L, 2L, 4L, 32L),
                listOf(256L, 128L, 32L, 1L),
                qBuf,
                0L,
                listOf(1L, 2L, 4L, 32L),
                listOf(256L, 128L, 32L, 1L),
                kBuf,
                0L,
                vBuf,
                listOf(256L, 128L, 32L, 1L),
                null,
                null,
                null,
                sdpaOut,
                listOf(256L, 128L, 32L, 1L),
                0.1767767f,
                false,
                SdpaDType.F32,
            )
            cmds.waitUntilCompleted()
            assertEquals(List(qElems) { 2.5f }, approx(readToVec<Float>(sdpaOut, qElems), 3))

            val vecOut = dev.newBuffer(2L * 32L * 4L, RESOURCE_OPTIONS)
            callSdpaVector(
                dev,
                cmds.commandEncoder(),
                kernels,
                0L,
                listOf(1L, 2L, 1L, 32L),
                qBuf,
                0L,
                listOf(1L, 2L, 4L, 32L),
                listOf(128L, 32L),
                kBuf,
                0L,
                listOf(128L, 32L),
                vBuf,
                vecOut,
                0.1767767f,
                1.0f,
                SdpaDType.F32,
            )
            cmds.waitUntilCompleted()
            assertEquals(List(64) { 2.5f }, approx(readToVec<Float>(vecOut, 64), 3))

            val interBuf = dev.newBuffer(2L * 32L * 32L * 4L, RESOURCE_OPTIONS)
            val sumsBuf = dev.newBuffer(2L * 32L * 4L, RESOURCE_OPTIONS)
            val maxsBuf = dev.newBuffer(2L * 32L * 4L, RESOURCE_OPTIONS)
            val vec2Out = dev.newBuffer(2L * 32L * 4L, RESOURCE_OPTIONS)
            callSdpaVector2pass(
                dev,
                cmds.commandEncoder(),
                kernels,
                0L,
                listOf(1L, 2L, 1L, 32L),
                qBuf,
                0L,
                listOf(1L, 2L, 4L, 32L),
                listOf(128L, 32L),
                kBuf,
                0L,
                listOf(128L, 32L),
                vBuf,
                vec2Out,
                interBuf,
                sumsBuf,
                maxsBuf,
                0.1767767f,
                1.0f,
                SdpaDType.F32,
            )
            cmds.waitUntilCompleted()
            assertEquals(List(64) { 2.5f }, approx(readToVec<Float>(vec2Out, 64), 3))

            assertMetalKernelError<MetalKernelError.SdpaHeadSizeMismatch> {
                callSdpaFull(
                    dev,
                    cmds.commandEncoder(),
                    kernels,
                    0L,
                    listOf(1L, 2L, 4L, 48L),
                    listOf(192L, 96L, 48L, 1L),
                    qBuf,
                    0L,
                    listOf(1L, 2L, 4L, 48L),
                    listOf(192L, 96L, 48L, 1L),
                    kBuf,
                    0L,
                    vBuf,
                    listOf(192L, 96L, 48L, 1L),
                    null,
                    null,
                    null,
                    sdpaOut,
                    listOf(192L, 96L, 48L, 1L),
                    0.125f,
                    false,
                    SdpaDType.F32,
                )
            }

            // 2. ArgSort + RMSNorm + LayerNorm + RoPE + Gather + Powf + Elu + ConstSet + Copy2d + Conv2dTranspose
            val sortIn = newBuffer(dev, listOf(4.0f, 1.0f, 3.0f, 2.0f))
            val sortOut = dev.newBuffer(16L, RESOURCE_OPTIONS)
            callArgSort(dev, cmds.commandEncoder(), kernels, "asort_asc_f32", 1L, 4L, 4L, BufferOffset.zeroOffset(sortIn), sortOut)
            cmds.waitUntilCompleted()
            assertEquals(listOf(1u, 3u, 2u, 0u), readToVec<UInt>(sortOut, 4))

            val normIn = newBuffer(dev, listOf(3.0f, 3.0f, 3.0f, 3.0f))
            val alpha = newBuffer(dev, listOf(2.0f, 2.0f, 2.0f, 2.0f))
            val beta = newBuffer(dev, listOf(0.5f, 0.5f, 0.5f, 0.5f))
            val rmsOut = dev.newBuffer(16L, RESOURCE_OPTIONS)
            val lnOut = dev.newBuffer(16L, RESOURCE_OPTIONS)
            callRmsNorm(dev, cmds.commandEncoder(), kernels, "rmsnorm_f32", 4L, 4L, 0.0f, normIn, 0L, alpha, 0L, rmsOut)
            callLayerNorm(dev, cmds.commandEncoder(), kernels, "layernorm_f32", 4L, 4L, 1e-5f, normIn, 0L, alpha, 0L, beta, 0L, lnOut)
            cmds.waitUntilCompleted()
            assertEquals(listOf(2.0f, 2.0f, 2.0f, 2.0f), approx(readToVec<Float>(rmsOut, 4), 3))
            assertEquals(listOf(0.5f, 0.5f, 0.5f, 0.5f), approx(readToVec<Float>(lnOut, 4), 3))

            val ropeSrc = newBuffer(dev, List(16) { 1.0f })
            val ropeCos = newBuffer(dev, List(16) { cos(0.0f) })
            val ropeSin = newBuffer(dev, List(16) { sin(0.0f) })
            val ropeOut = dev.newBuffer(64L, RESOURCE_OPTIONS)
            callRopeI(dev, cmds.commandEncoder(), kernels, "rope_i_f32", 2L, 8L, 8L, ropeSrc, 0L, ropeCos, 0L, ropeSin, 0L, ropeOut)
            callRope(dev, cmds.commandEncoder(), kernels, "rope_f32", 2L, 8L, 4L, 8L, ropeSrc, 0L, ropeCos, 0L, ropeSin, 0L, ropeOut)
            callRopeThd(dev, cmds.commandEncoder(), kernels, "rope_thd_f32", 1L, 2L, 2L, 4L, 16L, ropeSrc, 0L, ropeCos, 0L, ropeSin, 0L, ropeOut)
            cmds.waitUntilCompleted()
            assertEquals(List(16) { 1.0f }, approx(readToVec<Float>(ropeOut, 16), 4))

            val gatherIn = newBuffer(dev, listOf(10.0f, 20.0f, 30.0f, 40.0f))
            val gatherIds = newBuffer(dev, listOf(3u, 1u))
            val gatherOut = dev.newBuffer(8L, RESOURCE_OPTIONS)
            callGather(
                dev,
                cmds.commandEncoder(),
                kernels,
                "gather_u32_f32",
                listOf(4L),
                2L,
                0L,
                BufferOffset.zeroOffset(gatherIn),
                BufferOffset.zeroOffset(gatherIds),
                gatherOut,
            )
            cmds.waitUntilCompleted()
            assertEquals(listOf(40.0f, 20.0f), readToVec<Float>(gatherOut, 2))

            val powIn = newBuffer(dev, listOf(2.0f, 3.0f, 4.0f, 5.0f))
            val powOut = dev.newBuffer(16L, RESOURCE_OPTIONS)
            callPowf(dev, cmds.commandEncoder(), kernels, "powf_f32", 4L, 4L, BufferOffset.zeroOffset(powIn), powOut, 2.0f)
            cmds.waitUntilCompleted()
            assertEquals(listOf(4.0f, 9.0f, 16.0f, 25.0f), approx(readToVec<Float>(powOut, 4), 4))
            callPowfStrided(dev, cmds.commandEncoder(), kernels, "powf_f32_strided", listOf(4L), BufferOffset.zeroOffset(powIn), listOf(1L), powOut, 2.0f)
            callElu(dev, cmds.commandEncoder(), kernels, "elu_f32", 4L, 4L, BufferOffset.zeroOffset(powIn), powOut, 1.0f)
            callEluStrided(dev, cmds.commandEncoder(), kernels, "elu_f32_strided", listOf(4L), BufferOffset.zeroOffset(powIn), listOf(1L), powOut, 1.0f)
            callConstSetContiguous(dev, cmds.commandEncoder(), kernels, UnaryContiguous.constSet.FLOAT, 4L, 4L, 7.25f, BufferOffset.zeroOffset(powOut))
            cmds.waitUntilCompleted()
            assertEquals(listOf(7.25f, 7.25f, 7.25f, 7.25f), readToVec<Float>(powOut, 4))

            callConstSetStrided(dev, cmds.commandEncoder(), kernels, UnaryStrided.constSet.FLOAT, listOf(2L, 2L), 3.5f, listOf(2L, 1L), BufferOffset.zeroOffset(powOut))
            val copy2dOut = dev.newBuffer(16L, RESOURCE_OPTIONS)
            callCopy2d(dev, cmds.commandEncoder(), kernels, Copy2d.FLOAT, powOut, copy2dOut, 2L, 2L, 2L, 2L, 0L, 0L)
            callBinaryStrided(
                dev,
                cmds.commandEncoder(),
                kernels,
                "badd_f32_strided",
                4L,
                listOf(2L, 2L),
                BufferOffset.zeroOffset(powOut),
                listOf(2L, 1L),
                BufferOffset.zeroOffset(copy2dOut),
                listOf(2L, 1L),
                powOut,
            )
            callCastStrided(dev, cmds.commandEncoder(), kernels, "cast_f32_u32_strided", listOf(2L, 2L), BufferOffset.zeroOffset(powOut), listOf(2L, 1L), copy2dOut)
            callReduceStrided(dev, cmds.commandEncoder(), kernels, "fast_sum_f32_strided", listOf(2L, 2L), listOf(2L, 1L), 1L, BufferOffset.zeroOffset(powOut), powIn)
            cmds.waitUntilCompleted()
            assertEquals(listOf(7u, 7u, 7u, 7u), readToVec<UInt>(copy2dOut, 4))
            assertEquals(listOf(28.0f), readToVec<Float>(powIn, 1))

            // Convolution helpers
            val convBuf = newBuffer(dev, List(64) { 1.0f })
            val convKernel = newBuffer(dev, List(9) { 1.0f })
            val convOut = dev.newBuffer(1024L, RESOURCE_OPTIONS)
            callIm2col1dStrided(dev, cmds.commandEncoder(), kernels, "im2col1d_f32", listOf(1L, 1L, 8L), listOf(8L, 8L, 1L), 3L, 1L, 0L, 1L, BufferOffset.zeroOffset(convBuf), convOut)
            callCol2im1d(dev, cmds.commandEncoder(), kernels, "col2im1d_f32", listOf(1L, 6L, 1L), 3L, 1L, BufferOffset.zeroOffset(convOut), convBuf)
            callIm2colStrided(dev, cmds.commandEncoder(), kernels, "im2col_f32", listOf(1L, 1L, 8L, 8L), listOf(64L, 64L, 8L, 1L), 3L, 3L, 1L, 0L, 1L, BufferOffset.zeroOffset(convBuf), convOut)
            callUpsampleNearest2d(dev, cmds.commandEncoder(), kernels, "upsample_nearest2d_f32", listOf(1L, 1L, 4L, 4L), listOf(16L, 16L, 4L, 1L), 8L, 8L, BufferOffset.zeroOffset(convBuf), convOut)
            callUpsampleBilinear2d(dev, cmds.commandEncoder(), kernels, "upsample_bilinear2d_f32", listOf(1L, 1L, 4L, 4L), listOf(16L, 16L, 4L, 1L), 8L, 8L, false, 2.0, 2.0, BufferOffset.zeroOffset(convBuf), convOut)
            val cfg =
                CallConvTranspose2dCfg(
                    dilation = 1L,
                    stride = 1L,
                    padding = 0L,
                    outputPadding = 0L,
                    cOut = 1L,
                    outW = 6L,
                    outH = 6L,
                    bSize = 1L,
                    inputDims = listOf(1L, 1L, 4L, 4L),
                    inputStride = listOf(16L, 16L, 4L, 1L),
                    kernelDims = listOf(1L, 1L, 3L, 3L),
                    kernelStride = listOf(9L, 9L, 3L, 1L),
                    inputOffset = 0L,
                    kernelOffset = 0L,
                )
            callConvTranspose2d(dev, cmds.commandEncoder(), kernels, "conv_transpose2d_f32", cfg, convBuf, convKernel, convOut)
            cmds.waitUntilCompleted()

            // Quantized matmul + error check
            val qLhs = newBuffer(dev, List(32 * 32) { 1.0f })
            val qRhs = newBuffer(dev, List(32 * 32) { 1.0f })
            val qDst = dev.newBuffer(32L * 32L * 4L, RESOURCE_OPTIONS)
            callQuantizedMatmulMvT(dev, cmds.commandEncoder(), kernels, GgmlDType.F32, 1L, 1L, 32L, 32L, qLhs, 0L, qRhs, 0L, qDst)
            callQuantizedMatmulMmT(
                dev,
                cmds.commandEncoder(),
                kernels,
                GgmlDType.F32,
                listOf(1L, 1L, 32L, 32L),
                listOf(4096L, 4096L, 128L, 4L),
                qRhs,
                listOf(1L, 1L, 32L, 32L),
                listOf(4096L, 4096L, 128L, 4L),
                qLhs,
                0L,
                listOf(1L, 1L, 32L, 32L),
                0L,
                qDst,
            )
            assertMetalKernelError<MetalKernelError.UnsupportedDTypeForOp> {
                callQuantizedMatmulMmT(
                    dev,
                    cmds.commandEncoder(),
                    kernels,
                    GgmlDType.Q8_1,
                    listOf(1L, 1L, 32L, 32L),
                    listOf(1024L, 1024L, 32L, 1L),
                    qRhs,
                    listOf(1L, 1L, 32L, 32L),
                    listOf(1024L, 1024L, 32L, 1L),
                    qLhs,
                    0L,
                    listOf(1L, 1L, 32L, 32L),
                    0L,
                    qDst,
                )
            }
            cmds.waitUntilCompleted()

            // Blit fillBuffer + copyFromBuffer
            val blitSrc = dev.newBuffer(16L, RESOURCE_OPTIONS)
            val blitDst = dev.newBuffer(16L, RESOURCE_OPTIONS)
            val blit = cmds.blitCommandEncoder()
            blit.fillBuffer(blitSrc, BufferRange(0L, 16L), 0x2Au)
            blit.copyFromBuffer(blitSrc, 0L, blitDst, 0L, 16L)
            blit.drop()
            cmds.waitUntilCompleted()
            assertEquals(List(16) { 0x2Au.toUByte() }, readToVec<UByte>(blitDst, 16))
        }

    @Test
    fun hostAbiLayoutTileSelectionAndSources() {
        val gemmBytes =
            encodeHostDataToBytes(
                GemmParams(
                    m = 16,
                    n = 32,
                    k = 64,
                    lda = 64,
                    ldb = 32,
                    ldd = 32,
                    tilesN = 1,
                    tilesM = 1,
                    batchStrideA = 1024L,
                    batchStrideB = 2048L,
                    batchStrideD = 512L,
                    swizzleLog = 0,
                    gemmKIterationsAligned = 4,
                    batchNdim = 1,
                ),
            )
        assertEquals(72, gemmBytes.size)

        val attnBytes =
            encodeHostDataToBytes(
                AttnParams(
                    b = 1,
                    h = 2,
                    d = 32,
                    ql = 4,
                    kl = 4,
                    gqaFactor = 1,
                    scale = 0.1767767f,
                    softcapping = 1.0f,
                    nq = 1,
                    nk = 1,
                    nqAligned = 1,
                    nkAligned = 1,
                    qlRem = 4,
                    klRem = 4,
                    qlOff = 0,
                    qStrides = listOf(256L, 128L, 32L),
                    kStrides = listOf(256L, 128L, 32L),
                    vStrides = listOf(256L, 128L, 32L),
                    oStrides = listOf(256L, 128L, 32L),
                ),
            )
        assertEquals(160, attnBytes.size)

        val maskBytes = encodeHostDataToBytes(AttnMaskParams(mStrides = listOf(64L, 16L, 4L)))
        assertEquals(24, maskBytes.size)

        val constants =
            ConstantValues.new(
                listOf(
                    ConstantValue(0L, Value.Bool(true)),
                    ConstantValue(1L, Value.USize(8L)),
                    ConstantValue(2L, Value.F32(1.5f)),
                ),
            )
        assertEquals(3, constants.values.size)
        assertTrue(AFFINE.contains("affine_kernel"))
        assertTrue(SDPA.contains("sdpa_vector"))
        assertNotNull(Device.all())
    }
}

private inline fun <reified T : MetalKernelError> assertMetalKernelError(block: () -> Unit): T {
    val failure = assertFailsWith<MetalKernelException>(block = block)
    return assertIs<T>(failure.error)
}
