#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
V=${PYTHON:-python}
K=${R1_LOG:-experiments/out/r1_logs}; mkdir -p "$K"
export NUMBA_NUM_THREADS=1
step() {
  local ad=$1 w=$2; shift 2
  [ -f "$K/$ad.TAMAM" ] && { echo "[$(date +%H:%M:%S)] $ad zaten tamam"; return 0; }
  echo "[$(date +%H:%M:%S)] $ad basliyor"
  $V experiments/r1_factorial.py --dondurulmus --ek --workers "$w" "$@" > "$K/$ad.log" 2>&1
  if tail -1 "$K/$ad.log" | grep -q "^BITTI [0-9]* is, 0 hata$"; then
    touch "$K/$ad.TAMAM"; echo "[$(date +%H:%M:%S)] $ad tamam: $(tail -1 "$K/$ad.log")"
  else
    echo "[$(date +%H:%M:%S)] $ad BASARISIZ: $(tail -1 "$K/$ad.log")"; exit 1
  fi
}
for ay in slowk slow; do step "yv_grid_$ay" 20 --tur grid --ayar $ay --kollar psb_b; step "yv_rows_$ay" 20 --tur rows --ayar $ay --kollar psb_b; done
echo "[$(date +%H:%M:%S)] KUYRUK_BITTI"
