#!/usr/bin/env bash
# C2 with the T0..T5 breakdown, from one read at a time (T=1) to saturation. ~2 minutes.
# Usage: bash run_c2_timed.sh     (from the folder with c2_timed built; set SCRATCH first (see env.example.sh))
set -uo pipefail
SCRATCH=${SCRATCH:?set SCRATCH first (see env.example.sh)}
FILE="$SCRATCH/test.bin"
OUT="$SCRATCH/atrium/results/c2_timed_$(date +%Y%m%d-%H%M)"
mkdir -p "$OUT"
DUR=${DUR:-3}
echo "variant,mode,T,completion,timestamps,IOPS,queue_p50,submit_p50,device_p50,complete_p50,delivery_p50,total_p50,total_p99,cpu_pct,errors" > "$OUT/results.csv"

run() {
  local name=$1; shift
  echo "== $name"
  "$@" > "$OUT/$name.txt" 2>&1
  local rc=$?
  sed -n '2,$p' "$OUT/$name.txt" | grep -v '^CSV' | sed 's/^/   /'
  grep '^CSV' "$OUT/$name.txt" | sed 's/^CSV,//' >> "$OUT/results.csv"
  [[ $rc -ne 0 ]] && echo "   -> exit $rc (see $OUT/$name.txt)"
  sleep 1
}

for T in 1 4 16 64 128 512 2048; do
  run "c2t_T${T}_irq"    ./c2_timed -f "$FILE" -m thread -T $T -d $DUR
  run "c2t_T${T}_iopoll" ./c2_timed -f "$FILE" -m thread -T $T -d $DUR -i
done
# cost of the instrumentation itself (compare TOTAL with the runs above)
run "c2t_T1_irq_notime"   ./c2_timed -f "$FILE" -m thread -T 1   -d $DUR -x
run "c2t_T512_irq_notime" ./c2_timed -f "$FILE" -m thread -T 512 -d $DUR -x
# the GPU<->CPU path alone, one request at a time
run "c2t_T1_nossd"        ./c2_timed -f "$FILE" -m thread -T 1   -d $DUR -n

echo
echo "done: $OUT/results.csv"
column -s, -t "$OUT/results.csv"
