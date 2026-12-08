#!/usr/bin/env bash
# Dondurulmus yontemle (psb_b) sinama kumesi kosumu: tek gidis. Her parca TAMAM isaretiyle kaydedilir;
# yeniden baslatmada tamamlananlar atlanir. Ilk hatada durur (BASARISIZ).
cd "$(dirname "$0")/.." || exit 1
V=${PYTHON:-python}
K=${R1_LOG:-experiments/out/r1_logs}; mkdir -p "$K"
export NUMBA_NUM_THREADS=1
step() {  # ad, isci, kalan argumanlar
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
for ay in base var bay sep full; do step "grid_$ay" 6 --tur grid --ayar "$ay" --kollar psb_c,psb_cs,psb_b; done
for ay in base var bay sep full prox fullp; do step "rows_$ay" 6 --tur rows --ayar "$ay" --kollar psb_c,psb_cs,psb_b; done
step "ort_grid_full" 4 --tur grid --ayar full --kollar ortools1
step "ort_rows_fullp" 4 --tur rows --ayar fullp --kollar ortools1
step "ort_rows_full" 4 --tur rows --ayar full --kollar ortools1
echo "[$(date +%H:%M:%S)] KUYRUK_BITTI"
