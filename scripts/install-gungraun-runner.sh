#!/usr/bin/env bash
#
# Install the pinned gungraun-runner release binary.
#
# The runner must match the `gungraun` version in Cargo.lock exactly. CI uses
# the upstream archive so installing it never builds it from source. The
# archive's SHA-256 is pinned in tools/gungraun-runner/SHA256SUMS; unsupported
# platforms and checksum mismatches are hard errors.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/lib/pinned-download.sh
source "${ROOT_DIR}/scripts/lib/pinned-download.sh"

VERSION="$(pinned_version "${ROOT_DIR}/tools/gungraun-runner/VERSION")"
HOST="$(uname -s)-$(uname -m)"
[[ "${HOST}" == Linux-x86_64 ]] ||
  pinned_die "Unsupported gungraun-runner platform: ${HOST} (Linux x86_64 required)"

INSTALL_PREFIX="${GUNGRAUN_INSTALL_PREFIX:-${HOME}/.local}"
BINARY="${INSTALL_PREFIX}/bin/gungraun-runner"
NAME="gungraun-runner-v${VERSION}-x86_64-unknown-linux-gnu"
ARCHIVE="${NAME}.tar.gz"
URL="https://github.com/gungraun/gungraun/releases/download/v${VERSION}/${ARCHIVE}"

if [[ -x "${BINARY}" ]] &&
  "${BINARY}" --version 2>/dev/null | grep -qF -- " ${VERSION}"; then
  echo "gungraun-runner ${VERSION} already installed at ${BINARY}"
  exit 0
fi

EXPECTED_SHA="$(pinned_expected_sha "${ROOT_DIR}/tools/gungraun-runner/SHA256SUMS" "${ARCHIVE}")"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf -- "${TMP_DIR}"
}
trap cleanup EXIT

pinned_fetch_verified "${URL}" "${TMP_DIR}/${ARCHIVE}" "${EXPECTED_SHA}"
tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}" "${NAME}/gungraun-runner" ||
  pinned_die "Invalid gungraun-runner archive: ${ARCHIVE}"
mkdir -p "${INSTALL_PREFIX}/bin"
install -m 0755 "${TMP_DIR}/${NAME}/gungraun-runner" "${BINARY}"
echo "installed gungraun-runner ${VERSION} at ${BINARY}"
