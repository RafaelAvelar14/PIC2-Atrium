// Build: nvcc -O2 -std=c++17 -arch=sm_120 c2_timed.cu -o c2_timed -luring
// Run:   ./c2_timed -f $SCRATCH/test.bin -m thread -T 1 -d 3          (one read at a time)
//        ./c2_timed -f $SCRATCH/test.bin -m thread -T 512 -d 3 -i     (saturated, IOPOLL)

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

static const int BS = 4096;
static const int MAXT = 4096;
static const uint32_t S_FIRST = 32, S_STRIDE = 2;   // sample requests seq = 32, 34, 36, ...

struct alignas(64) Req  { uint32_t seq; uint32_t n; uint64_t off[32]; };
struct alignas(64) Resp { uint32_t seq; uint32_t err; char pad[56]; };
struct alignas(64) Ctl  { uint32_t stop; uint32_t abort; char pad[56]; };
struct alignas(64) Cal  { uint32_t ping; char p1[60]; uint32_t pong; char p2[60]; uint32_t abort; char p3[60]; };

using sys_u32 = cuda::atomic_ref<uint32_t, cuda::thread_scope_system>;

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__host__ __device__ inline uint64_t mix(uint64_t w, uint64_t i) {
  uint64_t x = w ^ (i * 0x9E3779B97F4A7C15ull); x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29; return x;
}

__host__ __device__ inline int sample_idx(uint32_t seq, int nsamp) {
  if (seq < S_FIRST || (seq - S_FIRST) % S_STRIDE) return -1;
  const uint32_t i = (seq - S_FIRST) / S_STRIDE;
  return i < (uint32_t)nsamp ? (int)i : -1;
}

struct Params {
  Req* req; Resp* resp; Ctl* ctl; const uint8_t* buf;
  uint64_t nblk; int warp_mode; int T; int nsamp;
  unsigned long long* reads;
  uint64_t* gts;                      // [A][nsamp][2]: T0, T5 (GPU clock), GPU memory
  uint64_t* chk_off; uint64_t* chk_sum; uint32_t* status;
};

__global__ void agents(Params p) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= p.T) return;
  const int lane = threadIdx.x & 31;
  const int agent = p.warp_mode ? (tid >> 5) : tid;
  const bool leader = !p.warp_mode || lane == 0;
  Req* rq = &p.req[agent];
  sys_u32 rseq(rq->seq), aseq(p.resp[agent].seq), stopf(p.ctl->stop), abrt(p.ctl->abort);

  uint64_t rng = 0x9E3779B97F4A7C15ull ^ ((uint64_t)tid * 0xD1B54A32D192ED03ull);
  unsigned long long done = 0; uint32_t seq = 0; bool first = true;

  for (int it = 0;; ++it) {
    int stop = 0;
    if ((it & 7) == 0 && leader) stop = stopf.load(cuda::memory_order_relaxed) | abrt.load(cuda::memory_order_relaxed);
    if (p.warp_mode) stop = __shfl_sync(0xffffffffu, stop, 0);
    if (stop) break;

    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    const uint64_t off = (rng % p.nblk) * BS;
    ++seq;
    const uint64_t t0 = gtimer();                                   // ---- T0

    if (p.warp_mode) {
      rq->off[lane] = off;
      __syncwarp();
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
      }
      if (!st && p.resp[agent].err) st = 2;
    }
    const uint64_t t5 = gtimer();                                   // ---- T5 (leader saw the answer)
    if (p.warp_mode) { st = __shfl_sync(0xffffffffu, st, 0); __syncwarp(); }
    if (st) { p.status[tid] = st; break; }

    if (leader) {
      const int si = sample_idx(seq, p.nsamp);
      if (si >= 0) { uint64_t* g = &p.gts[((size_t)agent * p.nsamp + si) * 2]; g[0] = t0; g[1] = t5; }
    }

    const uint8_t* blk = p.buf + ((uint64_t)agent * (p.warp_mode ? 32 : 1) + (p.warp_mode ? lane : 0)) * BS;
    const uint64_t* w = (const uint64_t*)blk;
    uint64_t s = 0;
    for (int j = 0; j < 8; ++j) s += mix(w[j], j);
    if (first) { p.chk_off[tid] = off; p.chk_sum[tid] = s; first = false; }
    ++done;
    if (p.warp_mode) __syncwarp();
  }
  p.reads[tid] = done;
}

// ---------------------------------------------------------------- clock alignment
// One GPU thread answers pings from the CPU and records its own clock at each ping.
__global__ void calib(Cal* c, uint64_t* g, int n) {
  sys_u32 ping(c->ping), pong(c->pong), ab(c->abort);
  for (int i = 1; i <= n; ++i) {
    const uint64_t t0 = gtimer();
    while (ping.load(cuda::memory_order_acquire) != (uint32_t)i) {
      if (ab.load(cuda::memory_order_relaxed) || gtimer() - t0 > 1000000000ull) return;
    }
    g[i - 1] = gtimer();
    pong.store((uint32_t)i, cuda::memory_order_release);
  }
}

static inline uint64_t now_ns() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec; }
static double cpu_s() { timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

struct Sync { int64_t off; uint64_t at; uint64_t best_rtt; bool ok; };   // gpu_time = cpu_time + off

static Sync clock_sync(Cal* hc, Cal* dc, uint64_t* dg, int n) {
  Sync r{0, 0, 0, false};
  memset(hc, 0, sizeof(Cal));
  calib<<<1, 1>>>(dc, dg, n);
  if (cudaGetLastError() != cudaSuccess) return r;
  std::vector<uint64_t> c0(n), c1(n), g(n);
  for (int i = 1; i <= n; ++i) {
    c0[i - 1] = now_ns();
    __atomic_store_n(&hc->ping, (uint32_t)i, __ATOMIC_RELEASE);
    while (__atomic_load_n(&hc->pong, __ATOMIC_ACQUIRE) != (uint32_t)i) {
      if (now_ns() - c0[i - 1] > 1000000000ull) { __atomic_store_n(&hc->abort, 1u, __ATOMIC_RELAXED); cudaDeviceSynchronize(); return r; }
      _mm_pause();
    }
    c1[i - 1] = now_ns();
  }
  if (cudaDeviceSynchronize() != cudaSuccess) return r;
  if (cudaMemcpy(g.data(), dg, 8 * n, cudaMemcpyDeviceToHost) != cudaSuccess) return r;
  std::vector<std::pair<uint64_t, int64_t>> v;                 // (round trip, offset)
  for (int i = 0; i < n; ++i) {
    const uint64_t mid = c0[i] + (c1[i] - c0[i]) / 2;
    v.push_back({c1[i] - c0[i], (int64_t)g[i] - (int64_t)mid});
  }
  std::sort(v.begin(), v.end());
  const int k = std::max(1, n / 10);                            // fastest 10%
  std::vector<int64_t> offs; for (int i = 0; i < k; ++i) offs.push_back(v[i].second);
  std::sort(offs.begin(), offs.end());
  r.off = offs[k / 2]; r.best_rtt = v[0].first; r.at = c0[n / 2]; r.ok = true;
  return r;
}

struct Stat { double p50, p99, mean; };
static Stat summarize(std::vector<double> v) {
  if (v.empty()) return {0, 0, 0};
  std::sort(v.begin(), v.end());
  double s = 0; for (double x : v) s += x;
  return {v[(size_t)(0.50 * (v.size() - 1))], v[(size_t)(0.99 * (v.size() - 1))], s / v.size()};
}

// ---------------------------------------------------------------- main (the CPU server)
int main(int argc, char** argv) {
  const char* path = nullptr; int T = 1, warp_mode = 0, nossd = 0, iopoll = 0, notime = 0, cpu = 10; double dur = 3;
  int opt;
  while ((opt = getopt(argc, argv, "f:m:T:d:c:inx")) != -1) {
    if (opt == 'f') path = optarg;
    else if (opt == 'm') warp_mode = strcmp(optarg, "warp") == 0;
    else if (opt == 'T') T = atoi(optarg);
    else if (opt == 'd') dur = atof(optarg);
    else if (opt == 'c') cpu = atoi(optarg);
    else if (opt == 'i') iopoll = 1;
    else if (opt == 'n') nossd = 1;
    else if (opt == 'x') notime = 1;
    else { fprintf(stderr, "usage: %s -f file [-m thread|warp] [-T n] [-d sec] [-c cpu] [-i] [-x] [-n]\n", argv[0]); return 1; }
  }
  if (!path) { fprintf(stderr, "-f <test file> is required\n"); return 1; }
  if (strncmp(path, "/dev/", 5) == 0) { fprintf(stderr, "refusing a device\n"); return 1; }
  struct stat st; if (stat(path, &st) || !S_ISREG(st.st_mode)) { fprintf(stderr, "not a regular file\n"); return 1; }
  if (T < 1 || T > MAXT || (warp_mode && T % 32)) { fprintf(stderr, "-T: 1..%d (warp mode: multiple of 32)\n", MAXT); return 1; }
  if (dur <= 0 || dur > 30) { fprintf(stderr, "-d must be in (0, 30]\n"); return 1; }

  cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
  if (sched_setaffinity(0, sizeof set, &set)) perror("sched_setaffinity (continuing)");

  const int A = warp_mode ? T / 32 : T, per = warp_mode ? 32 : 1;
  const int nsamp = std::min(4096, std::max(64, 65536 / A));   // samples per agent
  const size_t buf_bytes = (size_t)A * per * BS;

  int fd = open(path, O_RDONLY | O_DIRECT);
  if (fd < 0) { perror("open"); return 1; }

  Req* req; Resp* resp; Ctl* ctl; uint8_t* buf; Cal* cal;
  CK(cudaHostAlloc((void**)&req, sizeof(Req) * A, cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&resp, sizeof(Resp) * A, cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&ctl, sizeof(Ctl), cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&cal, sizeof(Cal), cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&buf, buf_bytes, cudaHostAllocMapped));
  memset(req, 0, sizeof(Req) * A); memset(resp, 0, sizeof(Resp) * A); memset(ctl, 0, sizeof(Ctl));

  io_uring ring; io_uring_params prm; memset(&prm, 0, sizeof prm);
  prm.flags = IORING_SETUP_CQSIZE | (iopoll ? IORING_SETUP_IOPOLL : 0); prm.cq_entries = 2 * MAXT;
  if (int e = io_uring_queue_init_params(MAXT, &ring, &prm); e < 0) { fprintf(stderr, "io_uring init failed: %s\n", strerror(-e)); return 1; }
  iovec iov{buf, buf_bytes};
  if (io_uring_register_buffers(&ring, &iov, 1) < 0) { fprintf(stderr, "register_buffers failed\n"); return 1; }
  if (io_uring_register_files(&ring, &fd, 1) < 0) { fprintf(stderr, "register_files failed\n"); return 1; }

  Params p; memset(&p, 0, sizeof p);
  CK(cudaHostGetDevicePointer((void**)&p.req, req, 0));
  CK(cudaHostGetDevicePointer((void**)&p.resp, resp, 0));
  CK(cudaHostGetDevicePointer((void**)&p.ctl, ctl, 0));
  CK(cudaHostGetDevicePointer((void**)&p.buf, buf, 0));
  Cal* dcal; CK(cudaHostGetDevicePointer((void**)&dcal, cal, 0));
  p.nblk = st.st_size / BS; p.warp_mode = warp_mode; p.T = T; p.nsamp = nsamp;
  CK(cudaMalloc((void**)&p.reads, 8 * T)); CK(cudaMemset(p.reads, 0, 8 * T));
  CK(cudaMalloc((void**)&p.gts, 16 * (size_t)A * nsamp)); CK(cudaMemset(p.gts, 0, 16 * (size_t)A * nsamp));
  CK(cudaMalloc((void**)&p.chk_off, 8 * T)); CK(cudaMalloc((void**)&p.chk_sum, 8 * T));
  CK(cudaMemset(p.chk_off, 0xff, 8 * T));
  CK(cudaMalloc((void**)&p.status, 4 * T)); CK(cudaMemset(p.status, 0, 4 * T));
  const int NCAL = 2000; uint64_t* dg; CK(cudaMalloc((void**)&dg, 8 * NCAL));

  // CPU timestamps: [A][nsamp][4] = T1..T4 (CPU clock)
  std::vector<uint64_t> cts((size_t)A * nsamp * 4, 0);
  std::vector<uint64_t> t1cur(A), t2cur(A), t3cur(A);

  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("C2-timed | GPU %s | mode %s | %d GPU threads = %d agents x %d reads | server cpu %d | %s%s | %.1f s\n",
         prop.name, warp_mode ? "warp" : "thread", T, A, per, cpu,
         nossd ? "NO SSD" : (iopoll ? "io_uring IOPOLL" : "io_uring irq"), notime ? " | CPU timestamps OFF" : "", dur);

  const Sync s0 = clock_sync(cal, dcal, dg, NCAL);                         // clocks, before
  if (!s0.ok) { fprintf(stderr, "clock sync failed\n"); return 1; }

  int bs = 256; while (T % bs) bs /= 2;
  agents<<<T / bs, bs>>>(p);
  CK(cudaGetLastError());

  std::vector<uint32_t> cur(A, 0), left(A, 0); std::vector<uint8_t> err(A, 0);
  std::vector<int> fresh; fresh.reserve(A);   // agents whose reads went into this scan's submit
  unsigned long long submits = 0, sqes = 0, cqes = 0; unsigned inflight = 0;
  const uint64_t t_start = now_ns(); const double c_start = cpu_s();
  uint64_t t_stop = 0; bool stopping = false;
  const uint64_t DUR = (uint64_t)(dur * 1e9);

  for (;;) {
    const uint64_t now = now_ns();
    if (!stopping && now - t_start >= DUR) { __atomic_store_n(&ctl->stop, 1u, __ATOMIC_RELEASE); stopping = true; t_stop = now; }
    if (stopping && cudaStreamQuery(0) != cudaErrorNotReady) break;
    if (now - t_start > DUR + 15000000000ull) { __atomic_store_n(&ctl->abort, 1u, __ATOMIC_RELAXED);
      fprintf(stderr, "kernel did not stop in time; aborting\n"); break; }

    // (a) scan the slots
    int new_sqes = 0; fresh.clear();
    for (int a = 0; a < A; ++a) {
      if (cur[a]) continue;
      const uint32_t s = __atomic_load_n(&req[a].seq, __ATOMIC_ACQUIRE);
      if (s == __atomic_load_n(&resp[a].seq, __ATOMIC_RELAXED)) continue;
      const uint64_t t1 = notime ? 0 : now_ns();                            // ---- T1
      if (nossd) {
        const int si = notime ? -1 : sample_idx(s, nsamp);
        resp[a].err = 0;
        const uint64_t t4 = notime ? 0 : now_ns();
        __atomic_store_n(&resp[a].seq, s, __ATOMIC_RELEASE);
        if (si >= 0) { uint64_t* c = &cts[((size_t)a * nsamp + si) * 4]; c[0] = t1; c[1] = t1; c[2] = t1; c[3] = t4; }
        continue;
      }
      const uint32_t n = req[a].n;
      for (uint32_t i = 0; i < n; ++i) {
        io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!sqe) { io_uring_submit(&ring); ++submits; sqe = io_uring_get_sqe(&ring); }
        io_uring_prep_read_fixed(sqe, 0, buf + ((size_t)a * per + i) * BS, BS, req[a].off[i], 0);
        sqe->flags |= IOSQE_FIXED_FILE;
        io_uring_sqe_set_data64(sqe, (uint64_t)a);
        ++new_sqes;
      }
      cur[a] = s; left[a] = n; err[a] = 0; t1cur[a] = t1; fresh.push_back(a);
    }
    // (b) submit everything found in this scan
    if (new_sqes) {
      io_uring_submit(&ring); ++submits; sqes += new_sqes; inflight += new_sqes;
      if (!notime) {
        const uint64_t t2 = now_ns();                                       // ---- T2
        for (int a : fresh) t2cur[a] = t2;
      }
    }
    // (c) reap. With IOPOLL nothing completes unless we ask the kernel to poll the device.
    if (iopoll && inflight) io_uring_enter(ring.ring_fd, 0, 0, IORING_ENTER_GETEVENTS, nullptr);
    io_uring_cqe* cqe; unsigned head, k = 0;
    uint64_t t3 = 0;
    io_uring_for_each_cqe(&ring, head, cqe) {
      if (!t3 && !notime) t3 = now_ns();                                    // ---- T3 (batch)
      const int a = (int)cqe->user_data;
      if (cqe->res != BS) err[a] = 1;
      if (--left[a] == 0) {
        const int si = notime ? -1 : sample_idx(cur[a], nsamp);
        t3cur[a] = t3;
        resp[a].err = err[a];
        const uint64_t t4 = notime ? 0 : now_ns();                          // ---- T4
        __atomic_store_n(&resp[a].seq, cur[a], __ATOMIC_RELEASE);
        if (si >= 0) { uint64_t* c = &cts[((size_t)a * nsamp + si) * 4]; c[0] = t1cur[a]; c[1] = t2cur[a]; c[2] = t3cur[a]; c[3] = t4; }
        cur[a] = 0;
      }
      ++k;
    }
    io_uring_cq_advance(&ring, k); cqes += k; inflight -= k;
    _mm_pause();
  }
  const double wall = ((t_stop ? t_stop : now_ns()) - t_start) * 1e-9, cpu_used = cpu_s() - c_start;
  const double elapsed = (now_ns() - t_start) * 1e-9;
  CK(cudaDeviceSynchronize());

  const Sync s1 = clock_sync(cal, dcal, dg, NCAL);                         // clocks, after
  if (!s1.ok) { fprintf(stderr, "clock sync (after) failed\n"); return 1; }
  auto to_gpu = [&](uint64_t c) -> int64_t {                               // CPU time -> GPU time
    const double f = s1.at == s0.at ? 0.0 : ((double)(int64_t)(c - s0.at)) / (double)(int64_t)(s1.at - s0.at);
    return (int64_t)c + s0.off + (int64_t)llround(f * (double)(s1.off - s0.off));
  };

  // ---- results ----
  std::vector<unsigned long long> reads(T); std::vector<uint32_t> status(T);
  std::vector<uint64_t> coff(T), csum(T), gts((size_t)A * nsamp * 2);
  CK(cudaMemcpy(reads.data(), p.reads, 8 * T, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(status.data(), p.status, 4 * T, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(coff.data(), p.chk_off, 8 * T, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(csum.data(), p.chk_sum, 8 * T, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(gts.data(), p.gts, 16 * (size_t)A * nsamp, cudaMemcpyDeviceToHost));
  unsigned long long total = 0; int bad = 0;
  for (int t = 0; t < T; ++t) { total += reads[t]; if (status[t]) ++bad; }

  std::vector<double> q, sb, dv, cp, dl, tot;
  for (int a = 0; a < A; ++a)
    for (int i = 0; i < nsamp; ++i) {
      const uint64_t* g = &gts[((size_t)a * nsamp + i) * 2];
      if (!g[0] || !g[1]) continue;
      tot.push_back((g[1] - g[0]) / 1e3);
      if (notime) continue;
      const uint64_t* c = &cts[((size_t)a * nsamp + i) * 4];
      if (!c[0] || !c[3]) continue;
      q.push_back((to_gpu(c[0]) - (int64_t)g[0]) / 1e3);
      sb.push_back(((int64_t)c[1] - (int64_t)c[0]) / 1e3);
      dv.push_back(((int64_t)c[2] - (int64_t)c[1]) / 1e3);
      cp.push_back(((int64_t)c[3] - (int64_t)c[2]) / 1e3);
      dl.push_back(((int64_t)g[1] - to_gpu(c[3])) / 1e3);
    }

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

  const Stat Q = summarize(q), S = summarize(sb), Dv = summarize(dv), C = summarize(cp), Dl = summarize(dl), TT = summarize(tot);
  const double unc = std::max(s0.best_rtt, s1.best_rtt) / 2e3;
  printf("  reads: %llu in %.2f s = %.0f IOPS (4 KB)%s\n", total, wall, total / wall, nossd ? "   [no SSD]" : "");
  printf("  clocks: offset drift during run %.2f us | fastest ping-pong %.2f us -> cross-clock segments +- %.2f us\n",
         (s1.off - s0.off) / 1e3, std::min(s0.best_rtt, s1.best_rtt) / 1e3, unc);
  printf("  per-request breakdown over %zu sampled requests (us):\n", tot.size());
  printf("                                                        p50      p99     mean\n");
  if (!notime) {
    printf("    queueing    T1-T0  GPU posts -> CPU sees        %8.2f %8.2f %8.2f   (cross-clock)\n", Q.p50, Q.p99, Q.mean);
    printf("    submit      T2-T1  CPU sees -> submit returns   %8.2f %8.2f %8.2f\n", S.p50, S.p99, S.mean);
    printf("    device      T3-T2  submitted -> CQE seen        %8.2f %8.2f %8.2f\n", Dv.p50, Dv.p99, Dv.mean);
    printf("    completion  T4-T3  CQE seen -> answer written   %8.2f %8.2f %8.2f\n", C.p50, C.p99, C.mean);
    printf("    delivery    T5-T4  answer -> GPU sees it        %8.2f %8.2f %8.2f   (cross-clock)\n", Dl.p50, Dl.p99, Dl.mean);
    printf("    sum of the five means                                           %8.2f\n", Q.mean + S.mean + Dv.mean + C.mean + Dl.mean);
  }
  printf("    TOTAL       T5-T0  (GPU clock only)          %8.2f %8.2f %8.2f\n", TT.p50, TT.p99, TT.mean);
  if (!notime && !nossd)
    printf("    not the device (total - device, mean): %.2f us = %.0f%% of the total\n",
           TT.mean - Dv.mean, TT.mean > 0 ? 100 * (TT.mean - Dv.mean) / TT.mean : 0.0);
  printf("  CPU server: %.0f%% of one core | %.1f reads per io_uring_submit\n",
         100 * cpu_used / elapsed, submits ? (double)sqes / submits : 0.0);
  printf("  correctness: %d of %d checked blocks differ from pread | threads with timeout/error: %d\n", wrong, checked, bad);
  printf("CSV,C2T,%s,%d,%s,%d,%.0f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.0f,%d\n",
         warp_mode ? "warp" : "thread", T, nossd ? "nossd" : (iopoll ? "iopoll" : "irq"), notime ? 0 : 1, total / wall,
         Q.p50, S.p50, Dv.p50, C.p50, Dl.p50, TT.p50, TT.p99, 100 * cpu_used / elapsed, wrong + bad);

  io_uring_unregister_files(&ring); io_uring_unregister_buffers(&ring); io_uring_queue_exit(&ring);
  close(fd);
  CK(cudaFreeHost(req)); CK(cudaFreeHost(resp)); CK(cudaFreeHost(ctl)); CK(cudaFreeHost(cal)); CK(cudaFreeHost(buf));
  return (wrong || bad) ? 3 : 0;
}
