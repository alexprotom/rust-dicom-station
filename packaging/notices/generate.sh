#!/usr/bin/env bash
# Write THIRD-PARTY-NOTICES.txt at the repository root: the licence of every
# crate the release links, with its full text, by cargo-about from
# Cargo.lock (about.toml: the accepted licences and the platforms; about.hbs:
# the layout). Every feature is on, because the packages ship rds-mcp and
# rds-pacs beside the viewer.
#
#   cargo install cargo-about --locked --features cli
#   packaging/notices/generate.sh [OUTPUT]
#
# The release workflow runs it once (job `notices`) and hands the file to
# every package's job; each package script copies it in when it is there:
# the Windows installer (installer/src/bin/pack.rs), the AppImage, the snap,
# the macOS app, the Android APK and the iOS app. Locally the file is not
# needed, and it is not committed (.gitignore).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="${1:-$root/THIRD-PARTY-NOTICES.txt}"

if ! command -v cargo-about >/dev/null 2>&1; then
    echo "cargo-about is not installed: cargo install cargo-about --locked --features cli" >&2
    exit 1
fi

cd "$root"
cargo about generate \
    --workspace \
    --all-features \
    --locked \
    --config "$here/about.toml" \
    --output-file "$out" \
    "$here/about.hbs"

# A file without any licence text in it means the template or the tool
# changed under us: refuse rather than ship an empty notice.
if ! grep -q "Permission is hereby granted" "$out"; then
    echo "$out holds no MIT licence text: check about.hbs" >&2
    exit 1
fi
echo "wrote $out ($(wc -c < "$out") bytes)"
