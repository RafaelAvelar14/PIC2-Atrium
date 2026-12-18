#!/usr/bin/env bash
# C2 with more and more GPU threads, with and without the SSD. ~2 minutes.
# Usage: bash run_c2_concurrency.sh     (from the folder with c2_concurrent built; set SCRATCH first)
set -uo pipefail
SCRATCH=${SCRATCH:?set SCRATCH first (see env.example.sh)}
FILE="$SCRATCH/test.bin"
OUT="$SCRATCH/atrium/results/c2_concurrency_$(date +%Y%m%d-%H%M)"
mkdir -p "$OUT"
DUR=${DUR:-3}

echo "variant,mode,T,nossd,backoff,IOPS,p50_us,p99_us,cpu_pct,errors" > "$OUT/results.csv"

run() {   # run one point, keep the full output and the CSV line
  local name=$1; shift
  echo "== $name"
  "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  tail -n 5 "$OUT/$name.txt" | grep -v '^CSV' | sed 's/^/   /'
  grep '^CSV' "$OUT/$name.txt" | sed 's/^CSV,/C2,/' >> "$OUT/results.csv"
  [[ $rc -ne 0 ]] && echo "   -> exit $rc (see $OUT/$name.txt)"
  sleep 1
}

for mode in thread warp; do
  for T in 32 128 512 1024 2048 4096; do
    run "c2_${mode}_T${T}_ssd"   ./c2_concurrent -f "$FILE" -m $mode -T $T -d $DUR
    run "c2_${mode}_T${T}_nossd" ./c2_concurrent -f "$FILE" -m $mode -T $T -d $DUR -n
  done
done
# polling with a pause: does it help when thousands of threads poll host memory?
run "c2_thread_T4096_ssd_b1000" ./c2_concurrent -f "$FILE" -m thread -T 4096 -d $DUR -b 1000

echo
echo "done: $OUT/results.csv"
column -s, -t "$OUT/results.csv"
