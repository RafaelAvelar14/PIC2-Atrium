
set -uo pipefail    


SCRATCH=${SCRATCH:?set SCRATCH to the local NVMe test directory}
FILE="$SCRATCH/test.bin"
SIZE=${SIZE:-20G}
OUT=${OUT:-$SCRATCH/atrium/results/g4/$(date +%Y%m%d-%H%M%S)}
RUNTIME=${RUNTIME:-10}      # seconds measured per run
RAMP=${RAMP:-2}             # seconds discarded at the start of each run

read -r -a PCORES <<< "${PCORES_LIST:-0 2 4 6 8 10 12 14}"
SQ_OFFSET=${SQ_OFFSET:-1}    #

if [[ "${QUICK:-0}" == "1" ]]; then
  BS=(4k 64k); QD=(1 64); JOBS=(1 4); MODES=(irq sqpoll); RUNTIME=5; RAMP=1
else
  BS=(4k 16k 64k 256k); QD=(1 4 16 64 256); JOBS=(1 2 4 8); MODES=(irq sqpoll iopoll)
fi

[[ -n "${MODES_LIST:-}" ]] && read -r -a MODES <<< "$MODES_LIST"

# ---------- safety checks ----------
FIO=$(command -v fio) || { echo "fio not found in PATH"; exit 1; }
case "$FILE" in /dev/*) echo "refusing to use a device: $FILE"; exit 1;; esac
[[ -b "$FILE" || -c "$FILE" ]] && { echo "refusing: $FILE is a device"; exit 1; }
for c in "${PCORES[@]}"; do
  [[ -d /sys/devices/system/cpu/cpu$((c + SQ_OFFSET)) ]] || { echo "CPU $((c + SQ_OFFSET)) (SQ thread) does not exist"; exit 1; }
  [[ -d /sys/devices/system/cpu/cpu$c ]] || { echo "CPU $c does not exist here (set PCORES_LIST)"; exit 1; }
done
mkdir -p "$OUT"

# ---------- facts about the machine ----------
DEV=$(findmnt -no SOURCE --target "$SCRATCH")          
CTRL=$(basename "$DEV" | sed -E 's/(nvme[0-9]+).*/\1/') 
POLLQ=$(cat /sys/module/nvme/parameters/poll_queues 2>/dev/null || echo 0)
MEMLOCK_KB=$(ulimit -l)                                  

temp_c() {  
  local f
  for f in /sys/class/nvme/"$CTRL"/hwmon*/temp1_input /sys/class/nvme/"$CTRL"/device/hwmon/hwmon*/temp1_input; do
    [[ -r "$f" ]] && { echo $(( $(cat "$f") / 1000 )); return; }
  done
  echo na
}


if [[ "$POLLQ" == "0" ]]; then
  kept=(); for m in "${MODES[@]}"; do [[ "$m" == *iopoll ]] || kept+=("$m"); done
  MODES=("${kept[@]}")
  echo "note: nvme poll_queues=0 -> skipping iopoll and sqiopoll modes"
fi


if [[ ! -f "$FILE" ]]; then
  echo "creating $FILE ($SIZE)..."
  "$FIO" --name=layout --filename="$FILE" --size="$SIZE" --rw=write --bs=1m \
         --direct=1 --ioengine=psync >/dev/null || { echo "layout failed"; exit 1; }
fi

{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "kernel: $(uname -r)"
  echo "fio: $($FIO --version)"; echo "file: $FILE ($SIZE) on $DEV (controller $CTRL)"
  echo "nvme poll_queues: $POLLQ"; echo "memlock limit (KB): $MEMLOCK_KB"
  echo "ssd temp at start (C): $(temp_c)"
  echo "cpu governor (cpu0): $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo na)"
  lsblk -d -o NAME,MODEL,SIZE,TRAN | grep -i nvme || true
} > "$OUT/env.txt"
cat "$OUT/env.txt"

to_kb() { local v=${1%k}; echo "$v"; }   

printf 'name\tmode\tbs\tqd\tjobs\tfixedbufs\ttemp_before\ttemp_after\texit\n' > "$OUT/runs.tsv"

runs=()
for mode in "${MODES[@]}"; do [[ -n "$mode" ]] && runs+=("$mode"); done
total=$(( ${#runs[@]} * ${#BS[@]} * ${#QD[@]} * ${#JOBS[@]} )); n=0

for mode in "${runs[@]}"; do
  case "$mode" in
    irq)    extra=() ;;                     
    sqpoll) extra=(--sqthread_poll=1) ;;  
    iopoll) extra=(--hipri=1) ;;          
    sqiopoll) extra=(--sqthread_poll=1 --hipri=1) ;;  
    *) echo "unknown mode: $mode"; exit 1 ;;
  esac
  for bs in "${BS[@]}"; do
    for qd in "${QD[@]}"; do
      for jobs in "${JOBS[@]}"; do
        n=$((n + 1))
        name="${mode}_bs${bs}_qd${qd}_j${jobs}"

        need_kb=$(( jobs * qd * $(to_kb "$bs") ))
        if [[ "$MEMLOCK_KB" == "unlimited" ]] || (( need_kb * 3 / 2 <= MEMLOCK_KB )); then
          fb=1
        else
          fb=0
        fi

SET).
        jobargs=()
        for c in "${PCORES[@]:0:$jobs}"; do
          jobargs+=(--name="${name}_cpu$c" --cpus_allowed="$c")
          [[ "$mode" == "sqpoll" || "$mode" == "sqiopoll" ]] && jobargs+=(--sqthread_poll_cpu=$((c + SQ_OFFSET)))
        done

        t0=$(temp_c)
        printf '[%3d/%3d] %-26s fixedbufs=%d temp=%sC\n' "$n" "$total" "$name" "$fb" "$t0"

        "$FIO" --filename="$FILE" --size="$SIZE" \
               --rw=randread --bs="$bs" --direct=1 --ioengine=io_uring \
               --iodepth="$qd" \
               --fixedbufs="$fb" --registerfiles=1 \
               --runtime="$RUNTIME" --ramp_time="$RAMP" --time_based \
               --group_reporting --randrepeat=0 --norandommap \
               --lat_percentiles=1 \
               "${extra[@]}" \
               --output-format=json --output="$OUT/$name.json" \
               "${jobargs[@]}"
        rc=$?
        [[ $rc -ne 0 ]] && echo "   -> FAILED (exit $rc), continuing"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
               "$name" "$mode" "$bs" "$qd" "$jobs" "$fb" "$t0" "$(temp_c)" "$rc" >> "$OUT/runs.tsv"
      done
    done
  done
done

echo "done: results in $OUT"
echo "next: python3 $(dirname "$0")/g4_to_csv.py $OUT"
