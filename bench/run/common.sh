
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY=${PY:-python}

export SPARTAN_REPO=${SPARTAN_REPO:-$PWD/external/SPARTAN}
export UCR_DIR=${UCR_DIR:-$PWD/data/UCR}
export TSB_DIR=${TSB_DIR:-$PWD/data/TSB-UAD}
export TSB_AD_U=${TSB_AD_U:-$PWD/data/TSB-AD-U}
export TSB_AD_M=${TSB_AD_M:-$PWD/data/TSB-AD-M}
$PY -c "import onlinespartan" 2>/dev/null || { echo "onlinespartan does not import: activate the venv (source .venv/bin/activate) and run 'make lib'"; exit 1; }

need() {
    for v in "$@"; do
    [[ -n "${!v:-}" && -d "${!v}" ]] || { echo "set $v to an existing folder (export $v=...)"; exit 1; }
  done
}

step() { echo; echo "== $*"; }

plots() {
  local script=$1 files=() ; shift
  while [[ $# -gt 0 && $1 != "--" ]]; do [[ -f "$1" ]] && files+=("$1"); shift; done
  [[ ${1:-} == "--" ]] && shift
  if ((${#files[@]})); then $PY "$script" --results "${files[@]}" "$@"; else echo "no results yet: $script skipped"; fi
}
