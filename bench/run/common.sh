# Sourced by every run script: repo root as working folder, the venv's python, and a check for each folder a task needs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."  # bench/run/ -> repo root
PY=${PY:-python}
# the data and the authors' repo live inside the repo, untracked (.gitignore); an exported variable still wins
export SPARTAN_REPO=${SPARTAN_REPO:-$PWD/external/SPARTAN}
export UCR_DIR=${UCR_DIR:-$PWD/data/UCR}
export TSB_DIR=${TSB_DIR:-$PWD/data/TSB-UAD}
export TSB_AD_U=${TSB_AD_U:-$PWD/data/TSB-AD-U}
export TSB_AD_M=${TSB_AD_M:-$PWD/data/TSB-AD-M}
$PY -c "import onlinespartan" 2>/dev/null || { echo "onlinespartan does not import: activate the venv (source .venv/bin/activate) and run 'make lib'"; exit 1; }

need() {  # need VAR...: stop before any work if a folder variable is unset or missing
  for v in "$@"; do
    [[ -n "${!v:-}" && -d "${!v}" ]] || { echo "set $v to an existing folder (export $v=...)"; exit 1; }
  done
}

step() { echo; echo "== $*"; }

plots() {  # plots SCRIPT RESULTS... [-- EXTRA...]: the figures from whichever results files exist, or a note when none does
  local script=$1 files=() ; shift
  while [[ $# -gt 0 && $1 != "--" ]]; do [[ -f "$1" ]] && files+=("$1"); shift; done
  [[ ${1:-} == "--" ]] && shift
  if ((${#files[@]})); then $PY "$script" --results "${files[@]}" "$@"; else echo "no results yet: $script skipped"; fi
}
