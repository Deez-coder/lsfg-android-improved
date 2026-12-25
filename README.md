# LSFG Android Improved

**Unofficial, beta.** Frame generation for Android games, without root. This is a modified version of
[LSFG-Android](https://github.com/FrankBarretta/LSFG-Android) by FrankBarretta, which brings
[lsfg-vk](https://github.com/PancakeTAS/lsfg-vk) by PancakeTAS to Android. It focuses on lower
delay, steadier frame pacing and easier setup.

It is an independent, unofficial project. Please report problems with this version here, not to the
original authors.

> [!IMPORTANT]
> You need your own legally bought copy of [Lossless Scaling](https://store.steampowered.com/app/993090/Lossless_Scaling/).
> `Lossless.dll` is not included and must not be uploaded here, in issues or in pull requests.

## What is different

- **Auto setup**: play for one to three minutes and the app recommends the best settings your phone can hold in that game.
- **Per-app presets**: each game can keep its own settings.
- **Reworked frame pacing**: generated frames are timed to the screen's refresh instead of a fixed sleep.
- **Direct display** (switch, off by default): sends frames straight to the screen, about 7 ms less delay on our test phone.
- **Less overhead**: reused buffers, separate compute and display threads, batched GPU work.
- **A more detailed benchmark** and several fixes.

It installs next to the original app instead of replacing it.

LSFG 4 is only in builds you make yourself (`assembleDebug`). It needs a Lossless Scaling 3.3 DLL and
was too heavy for our test phone.

## Beta: what to expect

- Tested on **one phone** (Galaxy S24 Ultra, Android 16) with one game. Other phones, especially with
  Mali or Xclipse graphics, may behave differently.
- Touches do not reach the game? See step 3 under [Install and use](#install-and-use).
- If the picture looks wrong with Direct display on, turn it off.
- Needs Android 10 or newer, a 64-bit ARM phone and Vulkan.
- `Lossless.dll` from Lossless Scaling 3.2.2 and 3.3.0 both worked on our test phone. The 3.3 one needs a
  graphics driver with the Vulkan memory model feature, so it may fail on some phones, for example with Mali graphics.
- Longest recorded session with this version and the 3.3 DLL: about 3 minutes. Longer play is not measured yet.
- Long sessions make phones hot. Auto setup only tests for a minute or two and cannot predict that.
- Auto setup cannot judge how the picture looks, does not test Direct display, and ignores a
  "Target FPS cap" while testing, so leave that cap off when you use it.
- Found a problem? Open an issue with your phone model, Android version, the game and your settings.
  Logs can contain the names of apps you selected, so look through them before posting.

## Measured so far

Galaxy S24 Ultra, one game at 30 fps, x2, 70 % capture, flow scale 0.25:

| Time from screen capture to picture on screen | |
|---|---|
| Standard display | about 40 ms (estimated) |
| Direct display | about 33 ms (measured) |

Frame generation always adds delay compared with playing without it. Other phones and games will
give other numbers. LSFG 4 worked on this phone but added about 10 ms and slowed the game from 30 to
25-26 fps. [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md) lists every change, how it was tested and what is
still unproven.

## Install and use

1. Install the APK (from Releases, if there is one, or build it yourself).
2. Pick your own `Lossless.dll`, then a game.
3. Turn on **Trusted overlay** under **Frame generation & pacing**, then enable
   **LSFG Improved Touch Passthrough** in Android's Accessibility settings. Without both, newer Android
   versions can block your touches in the game. If Android says the setting is restricted, open the
   app's App info page, tap the three dots and choose **Allow restricted settings**.
4. For lower delay, try **Direct display** under **Frame generation & pacing**.
5. Open **Game preset & Auto setup** and start Auto setup, or change the settings yourself.

The app captures the screen and draws on top of the game. It does not modify the game or read its
memory. Whether an online game accepts overlays is up to that game; use it there at your own risk.

## Build

Needs JDK 17, Android SDK 35, NDK 27.0.12077973 and CMake 3.22.1.

```sh
git clone --recurse-submodules <this repository>
cd <folder>/LSFG-Android-Application
./gradlew assembleDebug
./gradlew testDebugUnitTest
```

`./gradlew assembleRelease -PshareBuild=true` leaves out LSFG 4 and the extra benchmark modes.
Without your own signing key, release builds are signed with the debug key.

| Folder | Content |
|---|---|
| `LSFG-Android-Application/` | The app |
| `lsfg-vk-android/` | Frame generation library (LSFG 3.1) |
| `lsfg4-vk/` | Optional LSFG 4 engine |
| `tools/` | Pacing simulation and test programs |
| `docs/ORIGINAL_README.md` | README of the original project |

## Credits

- [FrankBarretta](https://github.com/FrankBarretta) and contributors: LSFG-Android, the app this is based on
- [PancakeTAS](https://github.com/PancakeTAS) and contributors: lsfg-vk
- [AreChen](https://github.com/AreChen/LSFG4-VK): LSFG4-VK
- [DXVK](https://github.com/doitsujin/dxvk): shader translator
- [volk](https://github.com/zeux/volk), [pe-parse](https://github.com/trailofbits/pe-parse), [toml11](https://github.com/ToruNiina/toml11), [PicoSHA2](https://github.com/okdshin/PicoSHA2), [Shizuku](https://github.com/RikkaApps/Shizuku), [libsu](https://github.com/topjohnwu/libsu)
- THS / Lossless Scaling: the frame generation itself. Not affiliated with this project.

Much of the code in this version was written with the help of an AI assistant (Claude).

## License

| Part | License |
|---|---|
| `LSFG-Android-Application/`, including the changes made here | [GPLv3](LSFG-Android-Application/LICENSE) |
| `lsfg-vk-android/` | [MIT](lsfg-vk-android/LICENSE.md) |
| `lsfg-vk-android/thirdparty/dxbc/` | [zlib](lsfg-vk-android/thirdparty/dxbc/LICENSE.md) |
| `lsfg4-vk/` | [GPLv3 only](lsfg4-vk/LICENSE), see its [NOTICE](lsfg4-vk/NOTICE.md) |
| Other top-level files | [MIT](LICENSE) |

The original README still describes an older "No Play Store, No Commercial Use" license, while the
app's `LICENSE` file is GPLv3. Out of respect for the author's wishes, this version is free and is
not published in app stores.
