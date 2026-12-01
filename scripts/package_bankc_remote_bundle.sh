#!/usr/bin/env bash
# Package the current dirty YiGraph source snapshot and reproducible BankC workspace.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="${YIGRAPH_HOME:-${REPO_DIR}/../yigraph-workspace}"
OUTPUT_DIR="${REPO_DIR}/remote-bundle"
INCLUDE_MODEL_CACHE=0

usage() {
  printf '%s\n' \
    'Usage: bash scripts/package_bankc_remote_bundle.sh [options]' \
    '' \
    'Options:' \
    '  --workspace DIR         Source YiGraph runtime workspace' \
    '  --output-dir DIR        Destination for archives (default: REPO/remote-bundle)' \
    '  --include-model-cache   Also archive the 1.3-GiB embedding and NLTK caches' \
    '  -h, --help              Show this help'
}

while (($#)); do
  case "$1" in
    --workspace)
      WORKSPACE_DIR="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --include-model-cache)
      INCLUDE_MODEL_CACHE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'ERROR: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for required in \
  "${REPO_DIR}/aag/engine/scheduler.py" \
  "${REPO_DIR}/aag/utils/stage_tracing.py" \
  "${REPO_DIR}/scripts/run_homogeneous_workloads.py" \
  "${REPO_DIR}/scripts/run_fixed_mixed_workload.py"; do
  if [[ ! -f "${required}" ]]; then
    printf 'ERROR: required current-snapshot file missing: %s\n' "${required}" >&2
    exit 1
  fi
done

for required in \
  "${WORKSPACE_DIR}/datasets/data/AMLSimBankC/graph/accounts.csv" \
  "${WORKSPACE_DIR}/datasets/data/AMLSimBankC/graph/transactions.csv" \
  "${WORKSPACE_DIR}/datasets/dataset_schemas/AMLSimBankC/graph_schemas.yaml" \
  "${WORKSPACE_DIR}/datasets/dataset_schemas/datasets.yaml"; do
  if [[ ! -f "${required}" ]]; then
    printf 'ERROR: required workspace file missing: %s\n' "${required}" >&2
    exit 1
  fi
done

declare -A EXPECTED_SHA256=(
  ["${WORKSPACE_DIR}/datasets/data/AMLSimBankC/graph/accounts.csv"]="8f98c512df9082d62dac4ef533b49f36df821b41a650eba8faf3ca0447b3b759"
  ["${WORKSPACE_DIR}/datasets/data/AMLSimBankC/graph/transactions.csv"]="185ed8ef9d6c081a6eeecc03b31510fbf7ff9ef6b7c4cfbb71138bf0065d0ec5"
  ["${WORKSPACE_DIR}/datasets/dataset_schemas/AMLSimBankC/graph_schemas.yaml"]="59489ee8fb8ab14e6248c6c1a5ba152acef148b8e4b519ced8149591d665a3a0"
)
for source_path in "${!EXPECTED_SHA256[@]}"; do
  actual_sha256="$(sha256sum "${source_path}" | awk '{print $1}')"
  if [[ "${actual_sha256}" != "${EXPECTED_SHA256[${source_path}]}" ]]; then
    printf 'ERROR: reference checksum mismatch for %s: %s\n' \
      "${source_path}" "${actual_sha256}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd -- "${OUTPUT_DIR}" && pwd)"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
REPO_NAME="$(basename -- "${REPO_DIR}")"
REPO_PARENT="$(dirname -- "${REPO_DIR}")"
SOURCE_ARCHIVE="${OUTPUT_DIR}/yigraph-source-${TIMESTAMP}.tar.gz"
WORKSPACE_ARCHIVE="${OUTPUT_DIR}/yigraph-bankc-workspace-${TIMESTAMP}.tar.gz"
CACHE_ARCHIVE="${OUTPUT_DIR}/yigraph-model-cache-${TIMESTAMP}.tar.gz"
PROVENANCE="${OUTPUT_DIR}/source-provenance-${TIMESTAMP}.txt"
CHECKSUMS="${OUTPUT_DIR}/SHA256SUMS-${TIMESTAMP}"

for output_path in \
  "${SOURCE_ARCHIVE}" "${WORKSPACE_ARCHIVE}" "${CACHE_ARCHIVE}" \
  "${PROVENANCE}" "${CHECKSUMS}"; do
  if [[ -e "${output_path}" ]]; then
    printf 'ERROR: refusing to overwrite existing bundle file: %s\n' \
      "${output_path}" >&2
    exit 1
  fi
done

TAR_EXCLUDES=(
  "--exclude=${REPO_NAME}/.git"
  "--exclude=${REPO_NAME}/.venv"
  "--exclude=${REPO_NAME}/.cache"
  "--exclude=${REPO_NAME}/build"
  "--exclude=${REPO_NAME}/results"
  "--exclude=${REPO_NAME}/remote-bundle"
  "--exclude=${REPO_NAME}/node_modules"
  "--exclude=${REPO_NAME}/docs-site/node_modules"
  "--exclude=${REPO_NAME}/web/node_modules"
  "--exclude=${REPO_NAME}/.pytest_cache"
  "--exclude=${REPO_NAME}/aag/expert_search_engine/data_process/openai_extractor/openai_config.json"
  "--exclude=${REPO_NAME}/aag/expert_search_engine/data_process/openai_extractor/openai_config_4o.json"
  "--exclude=__pycache__"
  "--exclude=*.pyc"
)
if [[ "${OUTPUT_DIR}/" == "${REPO_DIR}/"* ]]; then
  OUTPUT_RELATIVE="${OUTPUT_DIR#${REPO_DIR}/}"
  TAR_EXCLUDES+=("--exclude=${REPO_NAME}/${OUTPUT_RELATIVE}")
fi

tar -C "${REPO_PARENT}" -czf "${SOURCE_ARCHIVE}" \
  "${TAR_EXCLUDES[@]}" \
  "${REPO_NAME}"

tar -C "${WORKSPACE_DIR}" -czf "${WORKSPACE_ARCHIVE}" \
  knowledge_base \
  datasets/data/AMLSimBankC \
  datasets/dataset_schemas/AMLSimBankC \
  datasets/dataset_schemas/datasets.yaml

ARCHIVES=("${SOURCE_ARCHIVE}" "${WORKSPACE_ARCHIVE}")
if ((INCLUDE_MODEL_CACHE)); then
  MODEL_CACHE_ROOT="${WORKSPACE_DIR}/cache/llama_index/models--BAAI--bge-large-en-v1.5"
  MODEL_WEIGHTS="$(find -L "${MODEL_CACHE_ROOT}/snapshots" -type f -name model.safetensors -size +1000000k -print -quit 2>/dev/null || true)"
  if [[ -z "${MODEL_WEIGHTS}" ]]; then
    printf 'ERROR: complete BGE model cache missing under: %s\n' \
      "${MODEL_CACHE_ROOT}" >&2
    exit 1
  fi
  if [[ ! -d "${WORKSPACE_DIR}/cache/nltk/tokenizers/punkt_tab" || \
        ! -d "${WORKSPACE_DIR}/cache/nltk/corpora/stopwords" ]]; then
    printf 'ERROR: complete NLTK cache missing under: %s\n' \
      "${WORKSPACE_DIR}/cache/nltk" >&2
    exit 1
  fi
  tar -C "${WORKSPACE_DIR}" -czf "${CACHE_ARCHIVE}" cache/llama_index cache/nltk
  ARCHIVES+=("${CACHE_ARCHIVE}")
fi

{
  printf 'created_at=%s\n' "$(date --iso-8601=seconds)"
  printf 'repo=%s\nworkspace=%s\n' "${REPO_DIR}" "${WORKSPACE_DIR}"
  git -C "${REPO_DIR}" rev-parse HEAD 2>/dev/null || true
  git -C "${REPO_DIR}" status --short -- aag scripts tests docs 2>/dev/null || true
} > "${PROVENANCE}"

ARCHIVE_NAMES=()
for archive in "${ARCHIVES[@]}"; do
  ARCHIVE_NAMES+=("$(basename -- "${archive}")")
done
(
  cd -- "${OUTPUT_DIR}"
  sha256sum "${ARCHIVE_NAMES[@]}"
) > "${CHECKSUMS}"

printf 'SOURCE_ARCHIVE=%s\n' "${SOURCE_ARCHIVE}"
printf 'WORKSPACE_ARCHIVE=%s\n' "${WORKSPACE_ARCHIVE}"
if ((INCLUDE_MODEL_CACHE)); then
  printf 'MODEL_CACHE_ARCHIVE=%s\n' "${CACHE_ARCHIVE}"
fi
printf 'PROVENANCE=%s\n' "${PROVENANCE}"
printf 'CHECKSUMS=%s\n' "${CHECKSUMS}"
du -h "${ARCHIVES[@]}" "${PROVENANCE}" "${CHECKSUMS}"
