#!/usr/bin/env python3
"""Turn the JSON files of a G4 fio sweep into one CSV and a short summary.

Usage: python3 g4_to_csv.py <results_dir>
Writes <results_dir>/g4.csv. Prints:
  - best IOPS per block size (and the configuration that reached it)
  - QD1 latency per mode (the floor: one read at a time)
  - a Little's-law check for every run (L = IOPS x latency should be ~ QD x jobs)
"""
import csv, glob, json, os, sys


def load_runs_tsv(d):
    meta = {}
    p = os.path.join(d, "runs.tsv")
    if os.path.exists(p):
        with open(p) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                meta[r["name"]] = r
    return meta


def pct(block, key):
    return block.get("percentile", {}).get(key, 0) / 1e3   # ns -> us


def main(d):
    meta = load_runs_tsv(d)
    rows = []
    for path in sorted(glob.glob(os.path.join(d, "*.json"))):
        name = os.path.basename(path)[:-5]
        try:
            mode, bs, qd, jobs = name.split("_")
            bs, qd, jobs = bs[2:], int(qd[2:]), int(jobs[1:])
        except ValueError:
            continue
        txt = open(path).read()
        txt = txt[txt.find("{"):]             # fio may print notes before the JSON
        try:
            data = json.loads(txt)
        except json.JSONDecodeError:
            print(f"skipping {name}: not valid JSON (run probably failed)")
            continue
        job = data["jobs"][0]
        r = job["read"]
        lat = r.get("lat_ns", {})             # submit -> completion seen by fio
        if not lat.get("percentile"):
            lat = r.get("clat_ns", {})
        iops = r["iops"]
        lat_mean_us = lat.get("mean", 0) / 1e3
        m = meta.get(name, {})
        rows.append({
            "mode": mode, "bs": bs, "qd": qd, "jobs": jobs,
            "fixedbufs": m.get("fixedbufs", ""),
            "iops": round(iops),
            "bw_MBps": round(r["bw_bytes"] / 1e6, 1),
            "lat_mean_us": round(lat_mean_us, 1),
            "lat_p50_us": round(pct(lat, "50.000000"), 1),
            "lat_p99_us": round(pct(lat, "99.000000"), 1),
            "lat_p999_us": round(pct(lat, "99.900000"), 1),
            "usr_cpu_pct": round(job.get("usr_cpu", 0), 1),
            "sys_cpu_pct": round(job.get("sys_cpu", 0), 1),
            # Little's law: in-flight = throughput x latency; should be ~ qd*jobs
            "little_L": round(iops * lat_mean_us / 1e6, 1),
            "inflight": qd * jobs,
            "temp_before": m.get("temp_before", ""), "temp_after": m.get("temp_after", ""),
            "errors": job.get("error", 0),
        })
    if not rows:
        sys.exit(f"no results found in {d}")

    order = {"irq": 0, "sqpoll": 1, "iopoll": 2, "sqiopoll": 3}
    rows.sort(key=lambda r: (order.get(r["mode"], 9), int(r["bs"][:-1]), r["qd"], r["jobs"]))
    out = os.path.join(d, "g4.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} runs -> {out}\n")

    print(f"{'bs':>5} {'best IOPS':>10} {'MB/s':>8}  config")
    for bs in sorted({r['bs'] for r in rows}, key=lambda s: int(s[:-1])):
        b = max((r for r in rows if r["bs"] == bs), key=lambda r: r["iops"])
        print(f"{bs:>5} {b['iops']:>10} {b['bw_MBps']:>8}  {b['mode']} qd={b['qd']} jobs={b['jobs']}")

    print("\nQD1, 1 job, 4k (latency floor):")
    for r in rows:
        if r["bs"] == "4k" and r["qd"] == 1 and r["jobs"] == 1:
            print(f"  {r['mode']:>6}: mean {r['lat_mean_us']} us  p99 {r['lat_p99_us']} us  "
                  f"({r['iops']} IOPS, usr+sys cpu {r['usr_cpu_pct'] + r['sys_cpu_pct']:.0f}%)")

    bad = [r for r in rows if r["inflight"] and abs(r["little_L"] / r["inflight"] - 1) > 0.15]
    print(f"\nLittle's law within 15% in {len(rows) - len(bad)}/{len(rows)} runs")
    for r in bad[:10]:
        print(f"  off: {r['mode']} bs={r['bs']} qd={r['qd']} jobs={r['jobs']}: "
              f"L={r['little_L']} vs in-flight {r['inflight']}")
    errs = [r for r in rows if r["errors"]]
    if errs:
        print(f"\n{len(errs)} runs reported errors (see 'errors' column)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
