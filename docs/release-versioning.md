# Release and Versioning

## Versioning

The application version is defined once, for the whole workspace, in the
root `Cargo.toml`:

```toml
[workspace.package]
version = "0.12.16"
```

The root package and the domain crate take it with `version.workspace =
true`. It has to stay the first `version = "..."` line of the file: the
workflows and the packaging scripts read it with `sed` as the first such
line. GitHub Actions uses this value to create the GitHub Release tag:

```text
Cargo.toml version 0.12.16 -> Git tag v0.12.16
```

The version is **not incremented automatically**. It must be updated manually before merging a release into `main`.

Each version can only be released once. The [release workflow](../.github/workflows/release.yml) stops if the corresponding tag or GitHub Release already exists.

## Branch Workflow

The repository uses three branches:

```text
feature/* -> develop -> nightly -> main
```

* `develop`: active development; feature branches merge into it by pull request, which runs the full CI.
* `nightly`: the testing step. It is fast-forwarded from `develop` (`git push origin develop:refs/heads/nightly` - the full ref, because the rolling pre-release's tag is also called `nightly`); every push builds the Windows installer and the Android APK with lighter checks and updates the rolling [`nightly` pre-release](#nightly-builds).
* `main`: production-ready code and the release trigger. The pull request `nightly -> main` is the release candidate and runs the full CI; the merge releases.

## Creating a Release

### 1. Develop

Develop features on feature branches and merge them into `develop`.

### 2. Prepare the Release

When the code is ready:

1. Update the version in the root `Cargo.toml` on `develop`:

```toml
version = "0.2.0"
```

2. Push it to `nightly` (`git push origin develop:refs/heads/nightly`) and try the build it produces.
3. Open the pull request `nightly -> main` and let the full CI run.

### 3. Release

Once the release is approved, merge the pull request into `main`.

A push to `main` automatically triggers:

```text
.github/workflows/release.yml
```

The workflow:

1. Reads the version from `Cargo.toml`.
2. Checks that the version has not already been released.
   Beside the builds, writes `THIRD-PARTY-NOTICES.txt`, the licence of every crate the packages link with its full text, by cargo-about from `Cargo.lock` (job `notices`, `packaging/notices/`); every package job below copies it in, and a crate under a licence not accepted in `packaging/notices/about.toml` stops the release here.
3. Builds the Windows installer and the winget manifests for it.
4. Builds the Linux AppImage (`packaging/linux/appimage/build-appimage.sh`).
5. Builds the two macOS disk images, signed and notarised when the `MACOS_*` secrets are set (see [macOS](#macos)).
6. Builds the Android APK, signed with the release key from the `ANDROID_KEYSTORE_*` secrets, and fails without them (see [Android](#android)).
7. Builds the iOS `.ipa` (iPad and iPhone), signed for installation when the `IOS_*` secrets are set and uploaded to TestFlight when the `APP_STORE_CONNECT_*` secrets are set too (see [iOS](#ios)).
8. Builds the snap, tests it on the runner and releases it to the Snap Store, when the `SNAPCRAFT_STORE_CREDENTIALS` secret is set (see [Snap Store](#snap-store)).
9. Generates SHA256 checksums.
10. Creates the GitHub Release and uploads the binaries.
11. Submits the new version to winget, when the `WINGET_TOKEN` secret is set (see [winget](#winget)).
12. Writes the Homebrew cask, attaches it to the release and pushes it to the tap, when `HOMEBREW_TAP` and `HOMEBREW_TAP_TOKEN` are set (see [Homebrew](#homebrew)).

## Release Artifacts

Each successful release provides:

```text
rust-dicom-station-X.Y.Z-windows-x86_64.exe
rust-dicom-station-X.Y.Z-x86_64.AppImage
rust-dicom-station-X.Y.Z-macos-arm64.dmg
rust-dicom-station-X.Y.Z-macos-x86_64.dmg
rust-dicom-station-X.Y.Z-android-arm64.apk
rust-dicom-station-X.Y.Z-ios.ipa
rust-dicom-station-X.Y.Z-winget-manifests.zip
rust-dicom-station.rb
SHA256SUMS
THIRD-PARTY-NOTICES.txt
```

Models are not included in the release artifacts. They are downloaded by the application when required and stored in the configured models directory.

The installed program updates itself from these artifacts: *Start > Update Rust DICOM Station* (`rds-setup.exe --update`) follows GitHub's "latest release" link, downloads the Windows installer by the name above and runs it only if its hash matches the entry in `SHA256SUMS`. Two consequences for releases:

* keep the asset names and `SHA256SUMS` exactly as the workflow writes them - the updater looks them up by name;
* a release marked as a pre-release, or left as a draft, is never offered as an update.

A newer setup run over an older installation updates it in place; nothing has to be uninstalled first ([packaging/windows/installer/README.md](../packaging/windows/installer/README.md#updating)).

## Nightly builds

Every push to the `nightly` branch runs [nightly.yml](../.github/workflows/nightly.yml), which builds the Windows installer and the Android APK and replaces the files of the one pre-release tagged `nightly`:

```text
https://github.com/alexprotom/rust-dicom-station/releases/download/nightly/rust-dicom-station-nightly-windows-x86_64.exe
https://github.com/alexprotom/rust-dicom-station/releases/download/nightly/rust-dicom-station-nightly-android-arm64.apk
```

A nightly carries the version it is heading for with a pre-release suffix, `0.11.1-nightly.20261004T0930.g890dfc8` (the next version, the build time, the commit): it installs over the last release, the next release installs over it, and a later nightly over an earlier one. Being a pre-release it is never offered by the installed program's updater, winget or Homebrew; a newer nightly is installed by running it. The checks are fmt, clippy and the unit tests; the full test matrix runs on the pull request that takes `nightly` into `main`.

## winget

The package identifier is `RDS.RustDICOMStation`. Once it is in the [winget community repository](https://github.com/microsoft/winget-pkgs), users install and update with:

```text
winget install RDS.RustDICOMStation
winget upgrade RDS.RustDICOMStation
```

### First submission (once, by hand)

1. Let the release workflow publish a version, then download `rust-dicom-station-X.Y.Z-winget-manifests.zip` from the release and unpack it into a folder named `manifests`. It holds the three manifests (version, installer, default locale) with the installer's URL and SHA-256 already filled in.
2. Optionally test them on a Windows machine, from an elevated prompt:

   ```text
   winget settings --enable LocalManifestFiles
   winget validate --manifest .\manifests
   winget install --manifest .\manifests
   ```

3. Submit them, either with [wingetcreate](https://github.com/microsoft/winget-create):

   ```text
   wingetcreate submit --token <personal access token> .\manifests
   ```

   or by a pull request to `microsoft/winget-pkgs` that adds the files under `manifests/r/RDS/RustDICOMStation/X.Y.Z/`.
4. Wait for the pull request to pass validation and be merged. Reviewers may ask questions about the installer; the relevant facts are in [packaging/windows/installer/README.md](../packaging/windows/installer/README.md#winget).

### Every later release (automatic)

1. Create a classic personal access token with the `public_repo` and `workflow` scopes (*Settings > Developer settings > Personal access tokens > Tokens (classic)*). `workflow` is needed because the job first fast-forwards the fork's `master` to upstream's, and GitHub refuses that (as a 404) whenever the commits brought in change `winget-pkgs`' own `.github/workflows/`. Editing the scopes of an existing classic token keeps its value, so the secret need not be saved again.
2. Save it as the repository secret `WINGET_TOKEN` (*Settings > Secrets and variables > Actions*, or `gh secret set WINGET_TOKEN`).

From then on the `winget` job of the release workflow submits the manifests zip of each new release with [winget-create](https://github.com/microsoft/winget-create): it pushes a branch to the fork of `winget-pkgs` under the token's account (creating the fork if there is none) and opens the pull request *New version: RDS.RustDICOMStation version X.Y.Z*, which goes through validation and is merged without the new-package review. GitHub sometimes throttles reads of `winget-pkgs` (HTTP 429), so a failed submission is tried again up to three times, minutes apart, unless the pull request already exists; if all four attempts fail, re-run the failed job once the release is out (*Re-run failed jobs*, or `gh run rerun <run id> --failed`). Add the secret only after the first version has been merged, or the job opens a second new-package request. Without the secret the job is skipped. A release that went out before the secret existed is submitted by hand the same way as the first one, from its manifests zip.

## Snap Store

The snap is `rust-dicom-station` ([docs/snap.md](snap.md)). The `snap` job of the release workflow runs [snap.yml](../.github/workflows/snap.yml), which builds it, installs it on the runner, starts its three commands, and releases it to the `stable` channel, or to the channel named by the repository variable `SNAP_CHANNEL`. The GitHub Release does not wait for it, and the snap is not one of the release's files: users get it from the store.

```text
sudo snap install rust-dicom-station
```

Setting it up (register the name, the first upload, the `SNAPCRAFT_STORE_CREDENTIALS` secret) is described step by step in [docs/snap.md](snap.md#publishing). Until the secret exists the job builds and tests the snap and uploads nothing. *Actions > Snap > Run workflow* builds any branch the same way, for testing or for the `edge` / `beta` / `candidate` channels.

## macOS

Two disk images, one per architecture, both for **macOS 12 Monterey and
newer**: `rust-dicom-station-X.Y.Z-macos-arm64.dmg` and
`-macos-x86_64.dmg`. They are built by
[macos.yml](../.github/workflows/macos.yml), called by the `macos` job of
the release workflow; the GitHub Release waits for them like for the
Windows and Linux builds.

Pull requests do not build the images: the `macos` job of
[ci.yml](../.github/workflows/ci.yml) checks the code on macOS on every pull
request (clippy, the tests, the Intel cross-compilation, the iOS check) on a
single runner, because macOS arm64 runners are scarce and each job that asks
for one is a chance for a run to fail without checking anything. To try a
change to `packaging/macos/` before a release, run *Actions > macOS > Run
workflow* on the branch once the workflow is on `main`, or
`packaging/macos/build-app.sh` on a Mac.

Both are built on an **Apple Silicon** runner, the Intel half
cross-compiled. GitHub's `macos-15-intel` image is announced to be the last
x86_64 macOS runner and to go away in August 2027, and nothing in this
repository differs between the two architectures, so the Intel image is
inspected rather than run - architecture, deployment target, signature and
bundle contents, read back out of the finished `.dmg`. The floor is
enforced in three places at once (`MACOSX_DEPLOYMENT_TARGET`, the plist's
`LSMinimumSystemVersion`, and the load commands of the linked binary), and
a disagreement fails the build rather than a user's machine
([packaging/macos/README.md](../packaging/macos/README.md#macos-12-and-newer)).

With the secrets `MACOS_CERTIFICATE_BASE64`, `MACOS_CERTIFICATE_PASSWORD`
and `MACOS_SIGNING_IDENTITY` the bundle and the image are signed with a
Developer ID under the hardened runtime; adding `MACOS_NOTARY_APPLE_ID`,
`MACOS_NOTARY_PASSWORD` and `MACOS_NOTARY_TEAM_ID` sends the image to Apple
and staples the ticket into it, after which it opens by double-clicking.
Without them the images are signed ad-hoc: they run, but a user's first
launch has to be Finder's right-click ▸ *Open*
([docs/macos.md](macos.md#signing-and-notarisation)). *Actions ▸ macOS ▸ Run
workflow* builds both images of any branch the same way and attaches them to
the run.

Unlike Windows and Android, macOS has no in-place updater here: a newer
image is dragged over the old application. Settings, models and the archive
live outside the bundle and survive it.

## Homebrew

The cask is `rust-dicom-station`, one file covering both architectures. The
`homebrew` job writes it with
[packaging/macos/brew-cask.sh](../packaging/macos/brew-cask.sh) after the release exists, taking
the two checksums out of the release's own `SHA256SUMS` so the cask cannot
disagree with the files it points at, attaches it to the release as
`rust-dicom-station.rb`, and commits it to the tap named by the repository
variable `HOMEBREW_TAP` using the secret `HOMEBREW_TAP_TOKEN`.

```text
brew tap owner/tap
brew install --cask rust-dicom-station
brew upgrade --cask rust-dicom-station
```

Setting the tap up is three steps, once
([docs/macos.md](macos.md#homebrew)). Without the variable or the token the
job says so and succeeds - a release is never held up by it - and the cask
is still attached to the release.

## Android

The APK is built by [android.yml](../.github/workflows/android.yml), called by the `android` job of the release workflow; the GitHub Release waits for it like for the Windows and Linux builds. Its `versionName` is the version; its `versionCode` is the build time in minutes since 2024-01-01 UTC, so every build - release, nightly or local - has a higher code than every one before it and installs over it: Android refuses to install a package whose code is lower than the installed one.

The APK is signed with the release key from the four secrets `ANDROID_KEYSTORE_BASE64`, `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS` and `ANDROID_KEY_PASSWORD`; a release or nightly fails without them. Only a package signed with the same key as the installed one can update it in place, so the key is made once, kept outside the repository and used for local builds too (`packaging/android/release-key.sh`, [docs/android.md](android.md#signing)). *Actions > Android > Run workflow* builds any branch the same way and attaches the APK to the run (signed with a debug key, with a warning, when the secrets are missing).

## iOS

The `.ipa` is built by [ios.yml](../.github/workflows/ios.yml), called by the `ios` job of the release workflow; the GitHub Release waits for it like for the other platforms. The app is started on a simulated iPad and a simulated iPhone by the pull request that changes `packaging/ios/`, not by the release. `CFBundleShortVersionString` is the crate version; `CFBundleVersion`, the build number App Store Connect wants unique and rising, is `major * 10000 + minor * 100 + patch` followed by the minutes since 2024 (`909.1426211`), so a release never has to bump anything by hand.

Without secrets the `.ipa` is signed ad hoc and installs through a tool that re-signs it with the user's Apple ID. With `IOS_CERTIFICATE_BASE64`, `IOS_CERTIFICATE_PASSWORD` and `IOS_PROVISIONING_PROFILE_BASE64` it is signed for the devices (ad hoc profile) or the store (App Store profile) the profile covers, and with `APP_STORE_CONNECT_KEY_ID`, `APP_STORE_CONNECT_ISSUER_ID` and `APP_STORE_CONNECT_KEY_BASE64` as well, an App Store-signed release is uploaded to TestFlight ([docs/ios.md](ios.md#releasing)). A pull request that changes `packaging/ios/` builds the `.ipa` and the simulator run the same way, and *Actions > iOS > Run workflow* does so for any branch once the workflow is on `main`.

## Important Rule

Always update `Cargo.toml` to a new version before merging a new release into `main`.

For example:

```text
Current release: 0.1.0
Next release:    0.2.0
```

Do not push to `main` again with an already released version.
