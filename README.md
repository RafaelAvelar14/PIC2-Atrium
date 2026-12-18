# PIC2 — Preliminary results: GPU-requested reads through stock Linux io_uring

## Layout

| Folder | Step in the PIC | What it checks |
|---|---|---|
| `steps/s1_double_register/` | S1 | One pinned buffer registered with both io_uring and CUDA: the SSD writes, the GPU reads in place |
| `steps/s2_inplace_vs_copy/` | S2 | Reading a block in place vs. copying it to GPU memory first |
| `steps/s3_gpu_cpu_signals/` | S3 | GPU–CPU round trip through a flag in pinned memory (release/acquire) |
| `steps/s4_ssd_fio/` | S4 | Limit of the SSD with `fio` (block size × queue depth × jobs × completion mode) |
| `steps/s5_gpu_submit/` | S5 | A GPU thread writes io_uring SQEs and reads CQEs itself (SQPOLL, NO_MMAP) |
| `c2/` | C2 | Variant C2: many GPU threads post requests, one CPU thread serves them through io_uring, the GPU reads the block in place |

In `c2/`:
- `c2_concurrent.cu` + `run_c2_concurrency.sh`: throughput and latency from 32 to 1024 GPU threads.
- `c2_timed.cu` + `run_c2_timed.sh`: the T0–T5 breakdown of each read (queueing, submit, device, completion, delivery).


## Testbed

Intel Core i9-14900K, 128 GB RAM, NVIDIA RTX 5080 (16 GB, PCIe 5.0 x16, sm_120),
Kingston FURY Renegade 1 TB NVMe (PCIe 4.0 x4). Ubuntu 24.04, Linux 6.8, CUDA 13.0,
liburing, fio 3.43. NVMe `poll_queues = 4` (needed only for IOPOLL).

# Run

# S1

nvcc -O2 -std=c++17 -arch=sm_120 g1_double_register.cu -o g1_double_register -luring
./g1_double_register $SCRATCH/test.bin

# S2
nvcc -O2 -std=c++17 -arch=sm_120 g2_inplace_vs_copy.cu -o g2_inplace_vs_copy -luring
./g2_inplace_vs_copy $SCRATCH/test.bin

# S3
nvcc -O2 -std=c++17 -arch=sm_120 g3_pingpong.cu -o g3_pingpong
./g3_pingpong

# S4
bash g4_fio_sweep.sh
python3 g4_to_csv.py <results folder>
python3 g4_plots.py <results folder>/g4.csv

# S5
nvcc -O2 -std=c++17 -arch=sm_120 g5_gpu_submit.cu -o g5_gpu_submit -luring
./g5_gpu_submit $SCRATCH/test.bin

# C2
nvcc -O2 -std=c++17 -arch=sm_120 c2_concurrent.cu -o c2_concurrent -luring
bash run_c2_concurrency.sh

nvcc -O2 -std=c++17 -arch=sm_120 c2_timed.cu -o c2_timed -luring
bash run_c2_timed.sh
