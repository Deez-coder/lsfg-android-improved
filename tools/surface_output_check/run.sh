#!/bin/sh
# Needs zig (host C++ compiler) and VULKAN_HEADERS = a directory with vulkan/ and vk_video/.
set -e
H=$(cd "$(dirname "$0")" && pwd); C=$H/../../LSFG-Android-Application/app/src/main/cpp; O=${TMPDIR:-/tmp}
zig c++ -std=c++20 -O1 -g -fsanitize=undefined -Wno-everything -I"$H/stub" -I"$C" -I"$VULKAN_HEADERS" \
  "$H/surface_output_check.cpp" "$C/surface_output.cpp" -o "$O/surface_output_check.exe"
"$O/surface_output_check.exe" "$@"
