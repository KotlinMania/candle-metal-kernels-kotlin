@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package io.github.kotlinmania.candlemetalkernels.metal

import platform.Foundation.NSMakeRange

internal actual fun platformDidModifyRangeBuffer(buffer: NativeBufferHandle, location: Long, length: Long) {
    buffer.raw.didModifyRange(NSMakeRange(location.toULong(), length.toULong()))
}
