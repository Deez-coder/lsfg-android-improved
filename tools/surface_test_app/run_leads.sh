# Compares fixed and learned posting head starts on a running emulator.
# Env: ANDROID_HOME, JAVA_HOME, VKH (Vulkan headers), OUT (work folder), optional SERIAL. Run from the repo root.
export SDK=$ANDROID_HOME NDK=$ANDROID_HOME/ndk/27.0.12077973 VOLK=$PWD/lsfg-vk-android/thirdparty/volk
sh tools/surface_test_app/build.sh 2>&1 | tail -3; export MSYS_NO_PATHCONV=1
ADB="adb -s ${SERIAL:-emulator-5554}"
$ADB shell am force-stop lsfg.surfacetest; $ADB install -r $OUT/surfacetest.apk >/dev/null; $ADB logcat -c; $ADB shell am start -n lsfg.surfacetest/.Main --ez leads true >/dev/null
sleep 66; $ADB logcat -d | grep -E "RESULT" | cut -c43-330
