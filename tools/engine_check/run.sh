#!/bin/sh
# Builds the engine sources against the fake driver and runs the check. Needs zig and python.
# VULKAN_HEADERS: a folder holding vulkan/ and vk_video/ (the NDK sysroot has both).
set -e
here=$(cd "$(dirname "$0")" && pwd)
fg="$here/../../lsfg-vk-android/framegen"
out="${1:-$here/../../../build_scratch/engine_check}"
rm -rf "$out/src"; mkdir -p "$out/src"
cp -r "$fg/src" "$fg/include" "$fg/public" "$fg/v3.1_src" "$fg/v3.1p_src" "$fg/v3.1_include" "$fg/v3.1p_include" "$out/src/"
# The Android code path, compiled on the host.
grep -rl "__ANDROID__" "$out/src" | xargs sed -i 's/__ANDROID__/LSFG_ENGINE_CHECK/g'
grep -rhoE "\bvk[A-Z][A-Za-z0-9]+\b" "$fg/src" "$fg/v3.1_src" "$fg/v3.1p_src" "$fg/include" | grep -v "vkCmdPipelineBarrier2KHR" | sort -u | sed 's/.*/D(&)/' > "$out/vk_functions.inc"
echo 'PFN_vkCmdPipelineBarrier2KHR vkCmdPipelineBarrier2KHR = nullptr;' >> "$out/vk_functions.inc"
s="$out/src"
zig c++ -O1 -std=c++20 -w -DLSFG_ENGINE_CHECK=1 -DVK_USE_PLATFORM_ANDROID_KHR=1 \
  -I"$here/stub" -I"$out" -I"$s/include" -I"$s/public" -I"$s/v3.1_include" -I"$s/v3.1p_include" \
  -I"$fg/../thirdparty/volk" ${VULKAN_HEADERS:+-I"$VULKAN_HEADERS"} \
  "$here/engine_check.cpp" $(find "$s/src" "$s/v3.1_src" "$s/v3.1p_src" -name "*.cpp") -o "$out/engine_check.exe"
"$out/engine_check.exe"
