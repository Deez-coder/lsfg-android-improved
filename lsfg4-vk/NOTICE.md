# Provenance and license scope

LSFG4-VK is independently developed by AreChen. The original runtime, public API, sample and tests in this repository use the [GNU General Public License version 3 only](LICENSE), SPDX identifier GPL-3.0-only.

The graph, resource reader and executor originated in our own local LSFG 4.0 experiments for Android. The standalone API, Vulkan replay tool and tests are maintained here. They build without XStreaming, its player code or the AGPL FrameFlow-VK 3.1 runtime. This project is independent of the lsfg-vk project.

## Bundled dependencies

- The [DXBC translator](third_party/dxbc) is a standalone adaptation of [DXVK](https://github.com/doitsujin/dxvk). The starting snapshot is [the third-party DXBC directory used in XStreaming](https://github.com/AreChen/XStreaming/tree/dc0b98cc4e7f97b39900e8a559777f7ab3492628/android/app/src/main/cpp/lsfg_vendor/thirdparty/dxbc), version 2.6.2. Original credits and [zlib/libpng license](third_party/dxbc/LICENSE.md) are retained. Our changes to dxbc_modinfo.h, dxbc_compiler.h and dxbc_compiler.cpp add SPIR-V 1.4 and 1.5 targets and optional mixed-precision dot products. These files are marked. Khronos SPIR-V headers retain their own copyright and permission notices.
- [PicoSHA2](https://github.com/okdshin/PicoSHA2) is copyright 2017 okdshin, under the [MIT license](third_party/picosha2/LICENSE).

## External resources

Lossless Scaling, LSFG, the supplied model and its compute programs belong to their respective owners. No rights to them are granted by this repository. Use a copy you are entitled to use. Do not upload proprietary files, converted modules or shader dumps to issues or pull requests. Product names identify compatibility and imply no endorsement.
