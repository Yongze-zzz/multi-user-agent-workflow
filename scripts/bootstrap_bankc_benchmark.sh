#!/usr/bin/env bash
# Install the current YiGraph source snapshot and initialize a benchmark workspace.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_COMMAND="python3.13"
VENV_DIR="${REPO_DIR}/.venv"
WORKSPACE_DIR="${YIGRAPH_HOME:-${REPO_DIR}/../yigraph-workspace}"
INSTALL_MODE="validated"
OLLAMA_MODEL="qwen2.5:1.5b-instruct"
OLLAMA_PORT="60050"
PREPARED_DATA_DIR=""
SKIP_INSTALL=0
FORCE_DATASET=0

usage() {
  sed -n '2,120p' "${BASH_SOURCE[0]}" | sed -n '/^# Usage:/,/^$/p' | sed 's/^# \{0,1\}//'
}

# Usage:
#   bash scripts/bootstrap_bankc_benchmark.sh [options]
#
# Options:
#   --python COMMAND          Python command (default: python3.13)
#   --venv DIR               Virtual environment path (default: REPO/.venv)
#   --workspace DIR          YiGraph runtime workspace
#   --install-mode MODE      validated, requirements, or extras (default: validated)
#   --prepared-data-dir DIR  Directory containing prepared accounts.csv and transactions.csv
#   --ollama-model NAME      Ollama model name (default: qwen2.5:1.5b-instruct)
#   --ollama-port PORT       Local Ollama port (default: 60050)
#   --skip-install           Reuse an existing virtual environment
#   --force-dataset          Replace a different existing BankC dataset
#   -h, --help               Show this help

while (($#)); do
  case "$1" in
    --python)
      PYTHON_COMMAND="$2"
      shift 2
      ;;
    --venv)
      VENV_DIR="$2"
      shift 2
      ;;
    --workspace)
      WORKSPACE_DIR="$2"
      shift 2
      ;;
    --install-mode)
      INSTALL_MODE="$2"
      shift 2
      ;;
    --prepared-data-dir)
      PREPARED_DATA_DIR="$2"
      shift 2
      ;;
    --ollama-model)
      OLLAMA_MODEL="$2"
      shift 2
      ;;
    --ollama-port)
      OLLAMA_PORT="$2"
      shift 2
      ;;
    --skip-install)
      SKIP_INSTALL=1
      shift
      ;;
    --force-dataset)
      FORCE_DATASET=1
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

if [[ "${INSTALL_MODE}" != "validated" && \
      "${INSTALL_MODE}" != "requirements" && \
      "${INSTALL_MODE}" != "extras" ]]; then
  printf 'ERROR: --install-mode must be validated, requirements, or extras\n' >&2
  exit 2
fi
if [[ ! "${OLLAMA_PORT}" =~ ^[0-9]+$ ]] || ((OLLAMA_PORT < 1 || OLLAMA_PORT > 65535)); then
  printf 'ERROR: --ollama-port must be between 1 and 65535\n' >&2
  exit 2
fi
if [[ ! -f "${REPO_DIR}/pyproject.toml" || ! -f "${REPO_DIR}/requirements.txt" ]]; then
  printf 'ERROR: not a YiGraph source snapshot: %s\n' "${REPO_DIR}" >&2
  exit 2
fi

mkdir -p "${WORKSPACE_DIR}"
BOOTSTRAP_LOG="${WORKSPACE_DIR}/bootstrap.log"
exec > >(tee -a "${BOOTSTRAP_LOG}") 2>&1

printf 'YiGraph repository: %s\n' "${REPO_DIR}"
printf 'Virtual environment: %s\n' "${VENV_DIR}"
printf 'Runtime workspace: %s\n' "${WORKSPACE_DIR}"
printf 'Install mode: %s\n' "${INSTALL_MODE}"

if ((SKIP_INSTALL == 0)); then
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    command -v "${PYTHON_COMMAND}" >/dev/null 2>&1 || {
      printf 'ERROR: Python command not found: %s\n' "${PYTHON_COMMAND}" >&2
      exit 1
    }
    "${PYTHON_COMMAND}" -m venv "${VENV_DIR}"
  fi
  VENV_PYTHON="${VENV_DIR}/bin/python"
  "${VENV_PYTHON}" -m pip install --upgrade pip wheel 'setuptools==80.10.2'
  if [[ "${INSTALL_MODE}" == "validated" ]]; then
    if ! "${VENV_PYTHON}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'; then
      printf 'ERROR: validated mode needs Python >=3.12; use Python 3.13 for exact reproduction.\n' >&2
      exit 1
    fi
    "${VENV_PYTHON}" -m pip install \
      'torch==2.7.1' \
      --index-url https://download.pytorch.org/whl/cu126
    "${VENV_PYTHON}" -m pip install --editable "${REPO_DIR}[engine,pyg]" \
      'torch-geometric==2.6.1' \
      'networkx==3.7' \
      'numpy==2.5.5' \
      'scipy==1.18.1' \
      'pydantic==2.14.3' \
      'mcp==1.30.0' \
      'ollama==0.5.4' \
      'sympy==1.14.0' \
      'pandas==2.2.3' \
      'psutil==7.2.2' \
      'nvidia-ml-py==13.580.82' \
      'nltk==3.10.4' \
      'pytest==8.4.1'
  elif [[ "${INSTALL_MODE}" == "requirements" ]]; then
    "${VENV_PYTHON}" -m pip install -r "${REPO_DIR}/requirements.txt"
    "${VENV_PYTHON}" -m pip install --no-deps --editable "${REPO_DIR}"
  else
    "${VENV_PYTHON}" -m pip install --editable "${REPO_DIR}[engine,pyg,dev]" \
      psutil nvidia-ml-py nltk
  fi
else
  VENV_PYTHON="${VENV_DIR}/bin/python"
  if [[ ! -x "${VENV_PYTHON}" ]]; then
    printf 'ERROR: --skip-install requested but missing: %s\n' "${VENV_PYTHON}" >&2
    exit 1
  fi
fi

CONFIGURE_COMMAND=(
  "${VENV_PYTHON}"
  "${REPO_DIR}/scripts/configure_bankc_benchmark_workspace.py"
  --workspace "${WORKSPACE_DIR}"
  --ollama-model "${OLLAMA_MODEL}"
  --ollama-port "${OLLAMA_PORT}"
)
if [[ -n "${PREPARED_DATA_DIR}" ]]; then
  CONFIGURE_COMMAND+=(--prepared-data-dir "${PREPARED_DATA_DIR}")
fi
if ((FORCE_DATASET)); then
  CONFIGURE_COMMAND+=(--force-dataset)
fi
"${CONFIGURE_COMMAND[@]}"

mkdir -p \
  "${WORKSPACE_DIR}/cache/llama_index" \
  "${WORKSPACE_DIR}/cache/nltk" \
  "${WORKSPACE_DIR}/logs"

"${VENV_PYTHON}" -m pip check
"${VENV_PYTHON}" --version
"${VENV_PYTHON}" -c 'import yigraph; print("yigraph", yigraph.__version__)'

printf '\nDeployment bootstrap completed. This command does not install or start Ollama.\n'
printf 'Next: start Ollama on port %s, pull %s, then run preflight.\n' \
  "${OLLAMA_PORT}" "${OLLAMA_MODEL}"
printf 'BOOTSTRAP_LOG=%s\n' "${BOOTSTRAP_LOG}"
