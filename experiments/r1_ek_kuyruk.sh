#!/usr/bin/env bash
# Dondurulmus psb_b icin ek degerlendirme kollari (sinama kumesi): statik, harita ekseni, planlama gecikmesi.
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
step ek_grid_base 8 --tur grid --ayar base --kollar psb_b,psb_b+static,psb_b@axis0
step ek_grid_full 8 --tur grid --ayar full --kollar psb_b,psb_b+static
step ek_rows_base 8 --tur rows --ayar base --kollar psb_b,psb_b+static,psb_b+d60,psb_b+d300,psb_b+d900
step ek_rows_fullp 8 --tur rows --ayar fullp --kollar psb_b,psb_b+static
echo "[$(date +%H:%M:%S)] KUYRUK_BITTI"
