#!/bin/sh
# Builds the test APK without Gradle. Env: SDK (build-tools + platforms), NDK, JAVA_HOME, VOLK (folder with volk.h/.c), VKH (Vulkan headers), OUT, ABI triple.
set -e
H=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd); C=$H/../../LSFG-Android-Application/app/src/main/cpp
TRIPLE=${TRIPLE:-x86_64-linux-android29}; ABI=${ABI:-x86_64}
BT=$(ls -d "$SDK"/build-tools/* | tail -1); PLAT=$SDK/platforms/android-35/android.jar
rm -rf "$OUT/w"; mkdir -p "$OUT/w/lib/$ABI" "$OUT/w/classes"
# The emulator lacks VK_KHR_external_memory_fd, which nothing here uses.
grep -v "VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME" "$C/android_vk_session.cpp" > "$OUT/w/session.cpp"
T=$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin
"$T/clang++.exe" --target=$TRIPLE -std=c++20 -O2 -fPIC -shared -static-libstdc++ -DVK_USE_PLATFORM_ANDROID_KHR -DVK_NO_PROTOTYPES -Wno-everything \
  -I"$C" -I"$VOLK" -I"$VKH" "$H/surfacetest.cpp" "$C/surface_output.cpp" "$C/ahb_image_bridge.cpp" "$OUT/w/session.cpp" "$C/crash_reporter.cpp" \
  -x c++ "$VOLK/volk.c" -landroid -llog -lsync -ldl -o "$OUT/w/lib/$ABI/libsurfacetest.so"
"$JAVA_HOME/bin/javac" -nowarn -source 11 -target 11 -classpath "$PLAT" -d "$OUT/w/classes" "$H/java/lsfg/surfacetest/Main.java"
"$BT/d8.bat" --lib "$PLAT" --min-api 29 --output "$OUT/w" "$OUT"/w/classes/lsfg/surfacetest/*.class
"$BT/aapt2.exe" link -I "$PLAT" --manifest "$H/AndroidManifest.xml" -o "$OUT/w/u.apk"
(cd "$OUT/w" && "$JAVA_HOME/bin/jar" uf u.apk classes.dex lib)
"$BT/zipalign.exe" -f 4 "$OUT/w/u.apk" "$OUT/w/a.apk"
[ -f "$OUT/test.jks" ] || "$JAVA_HOME/bin/keytool" -genkeypair -keystore "$OUT/test.jks" -storepass testtest -alias t -keyalg RSA -dname CN=test -validity 9999
"$BT/apksigner.bat" sign --ks "$OUT/test.jks" --ks-pass pass:testtest --out "$OUT/surfacetest.apk" "$OUT/w/a.apk"
echo "built $OUT/surfacetest.apk"
