// Build: nvcc -O2 -std=c++17 -arch=sm_120 c2_concurrent.cu -o c2_concurrent -luring
// Run:   ./c2_concurrent -f $SCRATCH/test.bin -m warp -T 1024 -d 3
//        ./c2_concurrent -f $SCRATCH/test.bin -m thread -T 1024 -d 3 -n      (no SSD)

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <liburing.h>
#include <fcntl.h>
#include <immintrin.h>
#include <sched.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

static const int BS = 4096;            // bytes per read
static const int MAXT = 4096;          // max GPU threads (=> max 4096 reads in flight)
static const int NSAMP = 16;           // latency samples kept per GPU thread

struct alignas(64) Req  { uint32_t seq; uint32_t n; uint64_t off[32]; };   // 272 -> 320 B

struct alignas(64) Resp { uint32_t seq; uint32_t err; char pad[56]; };
struct alignas(64) Ctl  { uint32_t stop; uint32_t abort; char pad[56]; };

using sys_u32 = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__host__ __device__ inline uint64_t mix(uint64_t w, uint64_t i) {
  uint64_t x = w ^ (i * 0x9E3779B97F4A7C15ull); x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29; return x;
}

struct Params {
  Req* req; Resp* resp; Ctl* ctl;      // GPU-side pointers to the shared host memory
  const uint8_t* buf;                  // GPU-side pointer to the pinned data buffers
  uint64_t nblk;                       // blocks in the file
  int warp_mode;                       // 0 = thread agents, 1 = warp agents
  uint32_t backoff_ns;                 // sleep between polls of the response flag (0 = spin)
  unsigned long long* reads;           // per thread: completed 4 KB reads
  uint32_t* lat;                       // per thread: NSAMP request latencies (ns)
  uint64_t* chk_off; uint64_t* chk_sum;// per thread: first block read + checksum of its 64 B
  uint32_t* status;                    // 0 ok, 1 timeout, 2 io error
};

// Each GPU thread loops: pick a random block, ask for it, wait, touch the data. Until stop.
__global__ void agents(Params p) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int agent = p.warp_mode ? (tid >> 5) : tid;
  const bool leader = !p.warp_mode || lane == 0;   // who talks to the CPU
  Req* rq = &p.req[agent];
  sys_u32 rseq(rq->seq), aseq(p.resp[agent].seq), stopf(p.ctl->stop), abrt(p.ctl->abort);

  uint64_t rng = 0x9E3779B97F4A7C15ull ^ ((uint64_t)tid * 0xD1B54A32D192ED03ull);
  unsigned long long done = 0; uint32_t seq = 0, nsamp = 0;
  bool first = true;

  for (int it = 0;; ++it) {

    int stop = 0;
    if ((it & 7) == 0 && leader) stop = stopf.load(cuda::memory_order_relaxed) | abrt.load(cuda::memory_order_relaxed);
    if (p.warp_mode) stop = __shfl_sync(0xffffffffu, stop, 0);
    if (stop) break;


    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    const uint64_t off = (rng % p.nblk) * BS;
    ++seq;
    const uint64_t t0 = gtimer();


    if (p.warp_mode) {
      rq->off[lane] = off;                      // 32 lanes write 32 offsets (one 256 B burst)
      __syncwarp();                             // all lanes' writes happen-before lane 0's release
      if (leader) { rq->n = 32; rseq.store(seq, cuda::memory_order_release); }
    } else {
      rq->off[0] = off; rq->n = 1;
      rseq.store(seq, cuda::memory_order_release);
    }

    int st = 0;
    if (leader) {
      while (aseq.load(cuda::memory_order_acquire) != seq) {
        if (abrt.load(cuda::memory_order_relaxed)) { st = 1; break; }
        if (gtimer() - t0 > 1000000000ull) { abrt.store(1, cuda::memory_order_relaxed); st = 1; break; }
        if (p.backoff_ns) __nanosleep(p.backoff_ns);
      }
      if (!st && p.resp[agent].err) st = 2;
    }
    if (p.warp_mode) { st = __shfl_sync(0xffffffffu, st, 0); __syncwarp(); }
    if (st) { p.status[tid] = st; break; }
    const uint64_t t1 = gtimer();


    const uint8_t* blk = p.buf + ((uint64_t)agent * (p.warp_mode ? 32 : 1) + (p.warp_mode ? lane : 0)) * BS;
    const uint64_t* w = (const uint64_t*)blk;
    uint64_t s = 0;
    for (int j = 0; j < 8; ++j) s += mix(w[j], j);
    if (first) { p.chk_off[tid] = off; p.chk_sum[tid] = s; first = false; }

    ++done;
    if (nsamp < NSAMP && (it & 3) == 3) p.lat[tid * NSAMP + nsamp++] = (uint32_t)(t1 - t0);
    if (p.warp_mode) __syncwarp();   
  }
  p.reads[tid] = done;
}

static double now_s() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double cpu_s() { timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double pct(std::vector<double>& v, double p) { if (v.empty()) return 0; return v[(size_t)(p / 100 * (v.size() - 1))]; }

int main(int argc, char** argv) {
  const char* path = nullptr; int T = 1024, warp_mode = 1, nossd = 0, cpu = 10; double dur = 3;
  uint32_t backoff = 0; int opt;
  while ((opt = getopt(argc, argv, "f:m:T:d:c:b:n")) != -1) {
    if (opt == 'f') path = optarg;
    else if (opt == 'm') warp_mode = strcmp(optarg, "warp") == 0;
    else if (opt == 'T') T = atoi(optarg);
    else if (opt == 'd') dur = atof(optarg);
    else if (opt == 'c') cpu = atoi(optarg);
    else if (opt == 'b') backoff = (uint32_t)atoi(optarg);
    else if (opt == 'n') nossd = 1;
    else { fprintf(stderr, "usage: %s -f file [-m thread|warp] [-T threads] [-d sec] [-c cpu] [-b backoff_ns] [-n]\n", argv[0]); return 1; }
  }
  if (!path) { fprintf(stderr, "-f <test file> is required\n"); return 1; }
  if (strncmp(path, "/dev/", 5) == 0) { fprintf(stderr, "refusing a device\n"); return 1; }
  struct stat st; if (stat(path, &st) || !S_ISREG(st.st_mode)) { fprintf(stderr, "not a regular file\n"); return 1; }
  if (T < 32 || T > MAXT || T % 32) { fprintf(stderr, "-T must be a multiple of 32 in [32, %d]\n", MAXT); return 1; }
  if (dur <= 0 || dur > 30) { fprintf(stderr, "-d must be in (0, 30]\n"); return 1; }


  cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
  if (sched_setaffinity(0, sizeof set, &set)) perror("sched_setaffinity (continuing)");

  const int A = warp_mode ? T / 32 : T;              // number of agents
  const int per = warp_mode ? 32 : 1;                // reads per request
  const size_t buf_bytes = (size_t)A * per * BS;     // one 4 KB buffer per GPU thread

  int fd = open(path, O_RDONLY | O_DIRECT);
  if (fd < 0) { perror("open"); return 1; }
  const uint64_t nblk = st.st_size / BS;

  // shared host memory
  Req* req; Resp* resp; Ctl* ctl; uint8_t* buf;
  CK(cudaHostAlloc((void**)&req, sizeof(Req) * A, cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&resp, sizeof(Resp) * A, cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&ctl, sizeof(Ctl), cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&buf, buf_bytes, cudaHostAllocMapped));
  memset(req, 0, sizeof(Req) * A); memset(resp, 0, sizeof(Resp) * A); memset(ctl, 0, sizeof(Ctl));

  io_uring ring; io_uring_params prm; memset(&prm, 0, sizeof prm);
  prm.flags = IORING_SETUP_CQSIZE; prm.cq_entries = 2 * MAXT;
  if (io_uring_queue_init_params(MAXT, &ring, &prm) < 0) { fprintf(stderr, "io_uring init failed\n"); return 1; }
  iovec iov{buf, buf_bytes};
  if (io_uring_register_buffers(&ring, &iov, 1) < 0) { fprintf(stderr, "register_buffers failed\n"); return 1; }
  if (io_uring_register_files(&ring, &fd, 1) < 0) { fprintf(stderr, "register_files failed\n"); return 1; }

  Params p;
  CK(cudaHostGetDevicePointer((void**)&p.req, req, 0));
  CK(cudaHostGetDevicePointer((void**)&p.resp, resp, 0));
  CK(cudaHostGetDevicePointer((void**)&p.ctl, ctl, 0));
  CK(cudaHostGetDevicePointer((void**)&p.buf, buf, 0));
  p.nblk = nblk; p.warp_mode = warp_mode; p.backoff_ns = backoff;
  CK(cudaMalloc((void**)&p.reads, 8 * T)); CK(cudaMemset(p.reads, 0, 8 * T));
  CK(cudaMalloc((void**)&p.lat, 4 * T * NSAMP)); CK(cudaMemset(p.lat, 0, 4 * T * NSAMP));
  CK(cudaMalloc((void**)&p.chk_off, 8 * T)); CK(cudaMalloc((void**)&p.chk_sum, 8 * T));
  CK(cudaMemset(p.chk_off, 0xff, 8 * T));
  CK(cudaMalloc((void**)&p.status, 4 * T)); CK(cudaMemset(p.status, 0, 4 * T));

  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("C2 | GPU %s | mode %s | %d GPU threads = %d agents x %d reads | server cpu %d | %s | backoff %u ns | %.1f s\n",
         prop.name, warp_mode ? "warp" : "thread", T, A, per, cpu, nossd ? "NO SSD (answer at once)" : "io_uring + SSD",
         backoff, dur);


  int bs = 256; while (T % bs) bs /= 2;       
  agents<<<T / bs, bs>>>(p);
  CK(cudaGetLastError());

  std::vector<uint32_t> cur(A, 0);       // seq of the request being served (0 = none)
  std::vector<uint32_t> left(A, 0);      // reads still in flight for that agent
  std::vector<uint8_t> err(A, 0);
  unsigned long long submits = 0, sqes = 0, scans = 0, cqes = 0;
  const double t_start = now_s(), c_start = cpu_s();
  double t_stop = 0;
  bool stopping = false;

  for (;;) {
    const double now = now_s();
    if (!stopping && now - t_start >= dur) { __atomic_store_n(&ctl->stop, 1u, __ATOMIC_RELEASE); stopping = true; t_stop = now; }
    if (stopping && cudaStreamQuery(0) != cudaErrorNotReady) break;            // kernel finished
    if (now - t_start > dur + 15) { __atomic_store_n(&ctl->abort, 1u, __ATOMIC_RELAXED);
      fprintf(stderr, "kernel did not stop in time; aborting\n"); break; }

    // (a) scan the request slots for new requests
    ++scans; int new_sqes = 0;
    for (int a = 0; a < A; ++a) {
      if (cur[a]) continue;                                                    // still serving
      const uint32_t s = __atomic_load_n(&req[a].seq, __ATOMIC_ACQUIRE);
      if (s == __atomic_load_n(&resp[a].seq, __ATOMIC_RELAXED)) continue;     // nothing new
      if (nossd) { resp[a].err = 0; __atomic_store_n(&resp[a].seq, s, __ATOMIC_RELEASE); continue; }
      const uint32_t n = req[a].n;
      for (uint32_t i = 0; i < n; ++i) {
        io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!sqe) { io_uring_submit(&ring); ++submits; sqe = io_uring_get_sqe(&ring); }
        io_uring_prep_read_fixed(sqe, 0, buf + ((size_t)a * per + i) * BS, BS, req[a].off[i], 0);
        sqe->flags |= IOSQE_FIXED_FILE;
        io_uring_sqe_set_data64(sqe, (uint64_t)a);
        ++new_sqes;
      }
      cur[a] = s; left[a] = n; err[a] = 0;
    }
    // (b) one system call submits everything found in this scan
    if (new_sqes) { io_uring_submit(&ring); ++submits; sqes += new_sqes; }

    // (c) reap completions; answer an agent when all its reads are done
    io_uring_cqe* cqe; unsigned head, k = 0;
    io_uring_for_each_cqe(&ring, head, cqe) {
      const int a = (int)cqe->user_data;
      if (cqe->res != BS) err[a] = 1;
      if (--left[a] == 0) {
        resp[a].err = err[a];
        __atomic_store_n(&resp[a].seq, cur[a], __ATOMIC_RELEASE);
        cur[a] = 0;
      }
      ++k;
    }
    io_uring_cq_advance(&ring, k); cqes += k;
    _mm_pause();
  }
  const double wall = (t_stop ? t_stop : now_s()) - t_start, cpu_used = cpu_s() - c_start;

  // ---- results ----
  std::vector<unsigned long long> reads(T); std::vector<uint32_t> lat(T * NSAMP), status(T);
  std::vector<uint64_t> coff(T), csum(T);
  CK(cudaMemcpy(reads.data(), p.reads, 8 * T, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(lat.data(), p.lat, 4 * T * NSAMP, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(status.data(), p.status, 4 * T, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(coff.data(), p.chk_off, 8 * T, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(csum.data(), p.chk_sum, 8 * T, cudaMemcpyDeviceToHost));

  unsigned long long total = 0; int bad_status = 0;
  for (int t = 0; t < T; ++t) { total += reads[t]; if (status[t]) ++bad_status; }
  std::vector<double> ls; for (uint32_t v : lat) if (v) ls.push_back(v / 1e3);
  std::sort(ls.begin(), ls.end());

  // data check: the first block each GPU thread read, against pread()
  int checked = 0, wrong = 0;
  if (!nossd) {
    int fdr = open(path, O_RDONLY | O_DIRECT); uint8_t* ref;
    if (fdr >= 0 && posix_memalign((void**)&ref, BS, BS) == 0) {
      for (int t = 0; t < T && checked < 512; ++t) {
        if (coff[t] == ~0ull) continue;
        if (pread(fdr, ref, BS, coff[t]) != BS) break;
        uint64_t s = 0; for (int j = 0; j < 8; ++j) s += mix(((uint64_t*)ref)[j], j);
        ++checked; if (s != csum[t]) ++wrong;
      }
      free(ref); close(fdr);
    }
  }

  printf("  reads: %llu in %.2f s = %.0f IOPS (4 KB)%s\n", total, wall, total / wall,
         nossd ? "   [no SSD: requests answered, not read]" : "");
  printf("  request latency (GPU clock, post -> answer): p50 %.1f us  p99 %.1f us  max %.1f us  (%zu samples)\n",
         pct(ls, 50), pct(ls, 99), ls.empty() ? 0 : ls.back(), ls.size());
  printf("  CPU server: %.0f%% of one core | %.0f scans/s | %.1f reads per io_uring_submit | %llu CQEs\n",
         100 * cpu_used / (now_s() - t_start), scans / wall, submits ? (double)sqes / submits : 0.0, cqes);
  printf("  correctness: %d of %d checked blocks differ from pread | threads with timeout/error: %d\n",
         wrong, checked, bad_status);
  printf("CSV,%s,%d,%d,%u,%.0f,%.1f,%.1f,%.0f,%d\n", warp_mode ? "warp" : "thread", T, nossd, backoff,
         total / wall, pct(ls, 50), pct(ls, 99), 100 * cpu_used / (now_s() - t_start), wrong + bad_status);

  io_uring_unregister_files(&ring); io_uring_unregister_buffers(&ring); io_uring_queue_exit(&ring);
  close(fd);
  CK(cudaFreeHost(req)); CK(cudaFreeHost(resp)); CK(cudaFreeHost(ctl)); CK(cudaFreeHost(buf));
  return (wrong || bad_status) ? 3 : 0;
}
