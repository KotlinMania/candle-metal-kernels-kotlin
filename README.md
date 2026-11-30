# candle-metal-kernels-kotlin in Kotlin

[![GitHub link](https://img.shields.io/badge/GitHub-KotlinMania%2Fcandle-metal-kernels-kotlin-blue.svg)](https://github.com/KotlinMania/candle-metal-kernels-kotlin)
[![Maven Central](https://img.shields.io/maven-central/v/io.github.kotlinmania/candle-metal-kernels-kotlin)](https://central.sonatype.com/artifact/io.github.kotlinmania/candle-metal-kernels-kotlin)
[![Build status](https://img.shields.io/github/actions/workflow/status/KotlinMania/candle-metal-kernels-kotlin/ci.yml?branch=main)](https://github.com/KotlinMania/candle-metal-kernels-kotlin/actions)

This is a Kotlin Multiplatform line-by-line transliteration port of [`candle-metal-kernels`](https://github.com/huggingface/candle).

**Original Project:** This port is based on [`candle-metal-kernels`](https://github.com/huggingface/candle). All design credit and project intent belong to the upstream authors; this repository is a faithful port to Kotlin Multiplatform with no behavioural changes intended.

### Porting status

This is an **in-progress port**. The goal is feature parity with the upstream Rust crate while providing a native Kotlin Multiplatform API. Every Kotlin file carries a `// port-lint: source <path>` header naming its upstream Rust counterpart so the AST-distance tool can track provenance.

---

## Upstream README — `candle-metal-kernels`

> The text below is reproduced from [`https://github.com/huggingface/candle`](https://github.com/huggingface/candle). It is the upstream project's own description and remains under the upstream authors' authorship; links have been rewritten to absolute upstream URLs where appropriate so they continue to resolve from this repository.

# candle-metal-kernels

This crate contains Metal kernels used from candle.

---

## About this Kotlin port

### Installation

```kotlin
dependencies {
    implementation("io.github.kotlinmania:candle-metal-kernels-kotlin:0.10.2")
}
```

### Error values

`MetalKernelError` carries a kernel failure without inheriting from a platform exception, so its variants and messages are available in Swift. Kotlin code raises an error with `error.raise()`. After catching an exception, `MetalKernelError.fromException(exception)` returns the original domain error, or `null` for an unrelated exception. The original error and its cause are retained.

### Building

```bash
./gradlew build
./gradlew test
```

### Targets

Apple Metal targets (`BUILD_TARGETS.md` Profile 5 — `Metal.framework` is available on macOS, iOS, and tvOS; watchOS omits `Metal.framework`):

- macOS arm64 (`macosArm64` + Swift Export + XCFramework)
- iOS arm64 / simulator-arm64 (`iosArm64`, `iosSimulatorArm64` + XCFramework)
- tvOS arm64 / simulator-arm64 (`tvosArm64`, `tvosSimulatorArm64` + XCFramework)

### Porting guidelines

See [AGENTS.md](AGENTS.md) for translator discipline, port-lint header convention, and Rust → Kotlin idiom mapping.

### License

This Kotlin port is distributed under the same license terms as the upstream [`candle-metal-kernels`](https://github.com/huggingface/candle). See [LICENSE](LICENSE) (and any sibling `LICENSE-*` / `NOTICE` files mirrored from upstream) for the full text.

Original work copyrighted by the candle-metal-kernels authors.  
Kotlin port: Copyright (c) 2026 Sydney Renee and The Solace Project.

### Acknowledgments

Thanks to the [`candle-metal-kernels`](https://github.com/huggingface/candle) maintainers and contributors for the original Rust implementation. This port reproduces their work in Kotlin Multiplatform; bug reports about upstream design or behavior should go to the upstream repository.
