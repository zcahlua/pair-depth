#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
mode="${1:-help}"
case "$mode" in
  all|resume|pilot|preflight|verify|check) ;;
  *) printf '%s\n' 'Usage: bash run.sh {all|resume|pilot|preflight|verify|check}'; exit 64 ;;
esac
if [[ $# != 1 || "$(uname -s)" != Linux || "$(hostname -s)" != lhu-supgpu02 ]]; then
    printf '%s\n' 'E123 server entry only' >&2
    exit 2
fi
exe=/home/chenrq/miniforge3/envs/gnn270/bin/python
app="$PWD/e123.pyz"
jobs="${E123_JOBS:-2}"
digest="989218cecb95d6ccbf8e24918a0022d0870aed8744e068327d3030fd3b46c125"
if [[ ! -x "$exe" || ! "$jobs" =~ ^[1-4]$ ]]; then
    printf '%s\n' 'Check pinned interpreter and E123_JOBS=1..4' >&2
    exit 2
fi
sha256sum --check --strict CODE.sha256
exec 9>>.controller.lock
flock -n 9 || { echo 'This deployment is already running.' >&2; exit 2; }
log="$PWD/runner_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
run_stage() {
    local action="$1"
    local rc
    printf 'BEGIN %s %s\n' "$action" "$(date -u +%FT%TZ)" | tee -a "$log"
    if [[ "$action" == selfcheck || "$action" == countercheck ]]; then
        if "$exe" -I -B -S "$app" "$action" 2>&1 | tee -a "$log"; then rc=0; else rc=$?; fi
    else
        if "$exe" -I -B -S "$app" "$action" "$digest" "$jobs" 2>&1 | tee -a "$log"; then rc=0; else rc=$?; fi
    fi
    printf 'EXIT %s %s %s\n' "$action" "$rc" "$(date -u +%FT%TZ)" | tee -a "$log"
    if [[ "$rc" -ne 0 ]]; then exit "$rc"; fi
}
case "$mode" in
    check) run_stage selfcheck; run_stage countercheck ;;
    preflight) run_stage preflight ;;
    verify) run_stage verify ;;
    pilot|all|resume)
        run_stage selfcheck
        run_stage countercheck
        run_stage preflight
        run_stage pilot
        run_stage verify-pilot
        if [[ "$mode" != pilot ]]; then
            run_stage ref_valid
            run_stage ref_train
            run_stage free_valid
            run_stage verify
        fi ;;
esac
if [[ "$mode" == all || "$mode" == resume || "$mode" == verify ]]; then
    (
        cd /home/data/lulei/graph2edit-theory1/theory_work/PairDepth_E123_v1
        sha256sum --check --strict E123_RESULTS.zip.sha256
        cd public
        sha256sum --check --strict COMPLETE
        sha256sum --check --strict SHA256SUMS
    )
    echo 'E123_COMPLETE'
fi
