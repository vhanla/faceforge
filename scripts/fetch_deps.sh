#!/usr/bin/env bash
# Download the ONNX Runtime C/C++ SDK used by the native core.
#
# The GPU package is the "gpu_cuda13" build (ORT 1.31.x). It is dynamically
# linked against the CUDA 13 runtime and cuDNN 9, which must be installed on
# the machine for the CUDA provider to load. For a CPU-only machine, set
# ORT_FLAVOR=cpu (smaller download, no CUDA). When the GitHub release download
# fails (blocked host or a removed asset) the same SDK is taken from the
# official NuGet packages, which ship the same headers and libraries.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${ROOT}/third_party/onnxruntime"
VERSION="${ORT_VERSION:-1.31.1}"
FLAVOR="${ORT_FLAVOR:-gpu_cuda13}"

if [[ "${FLAVOR}" == "cpu" ]]; then
  PKG="onnxruntime-linux-x64-${VERSION}"
else
  PKG="onnxruntime-linux-x64-${FLAVOR}-${VERSION}"
fi

URL="https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/${PKG}.tgz"
TMP="${TMPDIR:-/tmp}/faceforge-${PKG}.tgz"

# GitHub releases keep one asset per CUDA flavor; NuGet publishes a single GPU
# build per version, so the fallback only serves the flavor of that version.
CUDA13_FROM="1.27.0"

version_ge() {
  [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]
}

nuget_flavor_for() {
  if version_ge "$1" "${CUDA13_FROM}"; then echo "gpu_cuda13"; else echo "gpu_cuda12"; fi
}

# Extracts the SDK out of a NuGet package into the layout the core expects
# (include/*.h plus lib/libonnxruntime*.so*). The package only carries the
# unversioned library, but its SONAME is libonnxruntime.so.1 (what the core and
# the packaged binaries load), so the link the release tarball has is recreated.
fetch_from_nuget() {
  local id
  if [[ "${FLAVOR}" == "cpu" ]]; then
    id="microsoft.ml.onnxruntime"
  else
    id="microsoft.ml.onnxruntime.gpu.linux"
    local want
    want="$(nuget_flavor_for "${VERSION}")"
    if [[ "${FLAVOR}" != "${want}" ]]; then
      echo "error: NuGet only publishes the ${want} build for ${VERSION};" >&2
      echo "       use ORT_FLAVOR=${want}, or ORT_VERSION=1.26.0 for CUDA 12." >&2
      return 1
    fi
  fi

  local url="https://api.nuget.org/v3-flatcontainer/${id}/${VERSION}/${id}.${VERSION}.nupkg"
  local nupkg="${TMPDIR:-/tmp}/faceforge-${id}-${VERSION}.nupkg"
  local unpack="${ROOT}/third_party/.ort-nuget"

  echo "==> downloading ONNX Runtime ${VERSION} (${FLAVOR}, NuGet)"
  echo "    ${url}"
  curl -L --fail --retry 3 --progress-bar -o "${nupkg}" "${url}"

  echo "==> extracting"
  rm -rf "${unpack}"
  mkdir -p "${unpack}"
  # Not every minimal image ships unzip; python3 is already needed for the
  # model export step, so use its zipfile module as the fallback.
  if command -v unzip >/dev/null 2>&1; then
    unzip -q "${nupkg}" -d "${unpack}"
  else
    python3 -m zipfile -e "${nupkg}" "${unpack}"
  fi

  local inc="${unpack}/build/native/include"
  if [[ ! -f "${inc}/onnxruntime_cxx_api.h" ]]; then
    inc="$(dirname "$(find "${unpack}" -name onnxruntime_cxx_api.h -print -quit)")"
  fi
  local lib="${unpack}/runtimes/linux-x64/native"
  if [[ ! -f "${lib}/libonnxruntime.so" ]]; then
    lib="$(dirname "$(find "${unpack}" -name 'libonnxruntime.so' -print -quit)")"
  fi
  if [[ ! -f "${inc}/onnxruntime_cxx_api.h" || ! -f "${lib}/libonnxruntime.so" ]]; then
    echo "error: ${id} ${VERSION} does not carry a Linux SDK" >&2
    return 1
  fi

  rm -rf "${DEST}"
  mkdir -p "${DEST}/include" "${DEST}/lib"
  cp "${inc}"/*.h "${DEST}/include/"
  cp -a "${lib}"/libonnxruntime*.so* "${DEST}/lib/"
  if [[ ! -e "${DEST}/lib/libonnxruntime.so.1" ]]; then
    ln -s libonnxruntime.so "${DEST}/lib/libonnxruntime.so.1"
  fi
  rm -rf "${unpack}" "${nupkg}"
}

if [[ -f "${DEST}/include/onnxruntime_cxx_api.h" ]]; then
  echo "ONNX Runtime already present in ${DEST}"
  exit 0
fi

echo "==> downloading ONNX Runtime ${VERSION} (${FLAVOR})"
echo "    ${URL}"
mkdir -p "${ROOT}/third_party"
if curl -L --fail --retry 3 --progress-bar -o "${TMP}" "${URL}"; then
  echo "==> extracting"
  rm -rf "${ROOT}/third_party/${PKG}"
  tar -xzf "${TMP}" -C "${ROOT}/third_party"
  rm -rf "${DEST}"
  mv "${ROOT}/third_party/${PKG}" "${DEST}"
  rm -f "${TMP}"
else
  echo "==> release download failed; falling back to NuGet"
  fetch_from_nuget
fi

if [[ ! -f "${DEST}/include/onnxruntime_cxx_api.h" ]]; then
  echo "error: extraction did not produce the expected include/ directory" >&2
  exit 1
fi

echo "==> ONNX Runtime ready at ${DEST}"
ldd "${DEST}/lib/libonnxruntime.so" 2>/dev/null | grep -E "cuda|cudnn" || true
