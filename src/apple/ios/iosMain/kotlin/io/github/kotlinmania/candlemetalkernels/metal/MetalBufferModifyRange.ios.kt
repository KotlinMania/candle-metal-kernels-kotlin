package io.github.kotlinmania.candlemetalkernels.metal

internal actual fun platformDidModifyRangeBuffer(buffer: NativeBufferHandle, location: Long, length: Long) {
    val maxLen = buffer.length()
    check(location >= 0L && length >= 0L && location + length <= maxLen) {
        "Modified range ($location..${location + length}) exceeds MTLBuffer length ($maxLen)"
    }
}
