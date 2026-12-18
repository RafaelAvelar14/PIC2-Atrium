#include <cuda/atomic>
#include <cuda_runtime.h>
#include <liburing.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

static const unsigned ENTRIES = 16;     // SQ entries (CQ gets 32): each ring fits in one 4 KB page
static const int SQ_CPU = 4;            // CPU for the kernel SQ-polling thread
static const int MAIN_CPU = 6;          // CPU for this program's helper loop
static const size_t BS = 4096;
static const int NA = 2000;             // test A reads
static const int NB = 50000;            // test B reads
static const int QB = 16;               // test B queue depth
static const int NSLOT = NA;            // data slots (8 MB)

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__host__ __device__ inline uint64_t mix(uint64_t w, uint64_t i) {
  uint64_t x = w ^ (i * 0x9E3779B97F4A7C15ull); x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29; return x;
}

struct Ring {               // device-side view of the io_uring (all pointers are GPU-usable)
  unsigned *sq_head, *sq_tail; io_uring_sqe* sqes; unsigned sq_mask, sq_entries;
  unsigned *cq_head, *cq_tail; io_uring_cqe* cqes; unsigned cq_mask;
  uint64_t buf_host_va;     // the kernel needs the HOST virtual address in sqe->addr
};
struct alignas(64) L { uint64_t v; char pad[56]; };
struct Sh { L abort, status, done, fail_at, bad_cqe; };  // status 1 ok, 2 timeout, 3 abort

using sys_u32 = cuda::atomic_ref<unsigned, cuda::thread_scope_system>;
using sys_u64 = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;

__global__ void gpu_io(Ring r, const uint64_t* offs, int n, int qd, int nslot,
                       uint32_t* lat, int* res, uint64_t* tsub, Sh* sh, uint64_t* t_total) {
  sys_u32 sq_tail(*r.sq_tail), sq_head(*r.sq_head), cq_tail(*r.cq_tail), cq_head(*r.cq_head);
  sys_u64 abrt(sh->abort.v);
  unsigned tail = sq_tail.load(cuda::memory_order_relaxed);
  unsigned chead = cq_head.load(cuda::memory_order_relaxed);
  int sub = 0, done = 0; uint64_t bad = 0;
  uint64_t start = gtimer(), last = start;

  while (done < n) {
    bool pushed = false;
    while (sub < n && sub - done < qd && tail - sq_head.load(cuda::memory_order_acquire) < r.sq_entries) {
      io_uring_sqe s; memset(&s, 0, sizeof s);
      s.opcode = IORING_OP_READ_FIXED;
      s.flags = IOSQE_FIXED_FILE;
      s.fd = 0;                                            // fixed file index 0
      s.off = offs[sub];
      s.addr = r.buf_host_va + (uint64_t)(sub % nslot) * BS;
      s.len = BS;
      s.buf_index = 0;                                     // fixed buffer index 0
      s.user_data = (uint64_t)sub;
      uint64_t w[8]; memcpy(w, &s, 64);                   // (memcpy: no aliasing tricks)
      volatile uint64_t* dst = (volatile uint64_t*)&r.sqes[tail & r.sq_mask];
      for (int k = 0; k < 8; ++k) dst[k] = w[k];         // 64-byte SQE over PCIe
      tsub[sub] = gtimer();                                 // submit time of this request
      ++tail; ++sub; pushed = true;
    }
    if (pushed) sq_tail.store(tail, cuda::memory_order_release);   // publish to the SQ thread

    unsigned ct = cq_tail.load(cuda::memory_order_acquire);
    if (ct != chead) {
      uint64_t now = gtimer();
      while (chead != ct) {
        io_uring_cqe* c = &r.cqes[chead & r.cq_mask];
        uint64_t ud = sys_u64(*(uint64_t*)&c->user_data).load(cuda::memory_order_relaxed);
        int rv = (int)sys_u32(*(unsigned*)&c->res).load(cuda::memory_order_relaxed);
        if (ud >= (uint64_t)n || res[ud] != INT32_MIN) { ++bad; }
        else { res[ud] = rv; lat[ud] = (uint32_t)(now - tsub[ud]); }
        ++chead; ++done;
      }
      cq_head.store(chead, cuda::memory_order_release);
      last = now;
    } else {
      if (abrt.load(cuda::memory_order_relaxed)) { sh->status.v = 3; sh->done.v = done; return; }
      if (gtimer() - last > 200000000ull) {               // no completion for 200 ms
        abrt.store(2, cuda::memory_order_relaxed);
        sh->status.v = 2; sh->done.v = done; sh->fail_at.v = done; return;
      }
    }
  }
  *t_total = gtimer() - start;
  sh->bad_cqe.v = bad; sh->done.v = done; sh->status.v = 1;
}

__global__ void gpu_sum(const uint64_t* buf, unsigned long long* out) {   // as in G1
  const uint64_t* w = buf + (size_t)blockIdx.x * (BS / 8); uint64_t s = 0;
  for (unsigned j = threadIdx.x; j < BS / 8; j += blockDim.x) s += mix(w[j], j);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(&out[blockIdx.x], (unsigned long long)s);
}

static double now_s() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double pct(std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[(size_t)(p / 100 * (v.size() - 1))]; }

// Run one GPU test while the CPU only watches. Returns false on failure.
static bool run(const char* name, io_uring& ring, Ring dr, Sh* sh, Sh* dsh, const std::vector<uint64_t>& offs,
                int n, int qd, int nslot, std::vector<double>& lat_us, double& secs, int& wakeups) {
  uint64_t* d_offs; uint32_t* d_lat; int* d_res; uint64_t* d_t; uint64_t* d_tsub;
  CK(cudaMalloc((void**)&d_tsub, 8 * n));
  CK(cudaMalloc((void**)&d_offs, 8 * n)); CK(cudaMalloc((void**)&d_lat, 4 * n));
  CK(cudaMalloc((void**)&d_res, 4 * n)); CK(cudaMalloc((void**)&d_t, 8));
  CK(cudaMemcpy(d_offs, offs.data(), 8 * n, cudaMemcpyHostToDevice));
  std::vector<int> init(n, INT32_MIN); CK(cudaMemcpy(d_res, init.data(), 4 * n, cudaMemcpyHostToDevice));
  memset(sh, 0, sizeof(Sh));

  gpu_io<<<1, 1>>>(dr, d_offs, n, qd, nslot, d_lat, d_res, d_tsub, dsh, d_t);
  CK(cudaGetLastError());
  wakeups = 0; double t0 = now_s(); cudaError_t q;
  while ((q = cudaStreamQuery(0)) == cudaErrorNotReady) {          // watch only
    if (IO_URING_READ_ONCE(*ring.sq.kflags) & IORING_SQ_NEED_WAKEUP) {
      io_uring_enter(ring.ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP, nullptr); ++wakeups;
    }
    if (now_s() - t0 > 30) { __atomic_store_n(&sh->abort.v, 1, __ATOMIC_RELAXED); }
    if (now_s() - t0 > 40) { fprintf(stderr, "kernel stuck, exiting\n"); exit(2); }
    usleep(50);
  }
  CK(q);
  std::vector<uint32_t> lat(n); std::vector<int> res(n); uint64_t tt;
  CK(cudaMemcpy(lat.data(), d_lat, 4 * n, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(res.data(), d_res, 4 * n, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&tt, d_t, 8, cudaMemcpyDeviceToHost));
  int ok = 0, err = 0, missing = 0; int first_err = 0;
  for (int i = 0; i < n; ++i) {
    if (res[i] == (int)BS) { ++ok; lat_us.push_back(lat[i] / 1e3); }
    else if (res[i] == INT32_MIN) ++missing;
    else { if (!err) first_err = res[i]; ++err; }
  }
  secs = tt / 1e9;
  printf("  %s: status %llu | completed %d/%d | errors %d%s%s | missing %d | bad CQEs %llu | SQ wake-ups by CPU %d\n",
         name, (unsigned long long)sh->status.v, ok, n, err,
         err ? " (first: " : "", err ? (std::string(strerror(-first_err)) + ")").c_str() : "",
         missing, (unsigned long long)sh->bad_cqe.v, wakeups);
  CK(cudaFree(d_tsub)); CK(cudaFree(d_offs)); CK(cudaFree(d_lat)); CK(cudaFree(d_res)); CK(cudaFree(d_t));
  return sh->status.v == 1 && ok == n && sh->bad_cqe.v == 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <test file on local NVMe>\n", argv[0]); return 1; }
  const char* path = argv[1];
  if (strncmp(path, "/dev/", 5) == 0) { fprintf(stderr, "refusing a device\n"); return 1; }
  struct stat st; if (stat(path, &st) || !S_ISREG(st.st_mode)) { fprintf(stderr, "not a regular file\n"); return 1; }
  int fd = open(path, O_RDONLY | O_DIRECT), fd_ref = open(path, O_RDONLY | O_DIRECT);
  if (fd < 0 || fd_ref < 0) { perror("open"); return 1; }
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(MAIN_CPU, &set); sched_setaffinity(0, sizeof set, &set);

  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("G5 GPU-submitted io_uring | GPU %s | SQPOLL thread on cpu %d | ring %u entries\n", p.name, SQ_CPU, ENTRIES);

  size_t ring_mem = 4 * 4096;
  void* rmem = mmap(nullptr, ring_mem, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (rmem == MAP_FAILED) { perror("mmap"); return 1; }
  memset(rmem, 0, ring_mem);
  io_uring ring; io_uring_params prm; memset(&prm, 0, sizeof prm);
  prm.flags = IORING_SETUP_SQPOLL | IORING_SETUP_SQ_AFF;
  prm.sq_thread_cpu = SQ_CPU; prm.sq_thread_idle = 1000;   // ms
  int r = io_uring_queue_init_mem(ENTRIES, &ring, &prm, rmem, ring_mem);
  if (r < 0) { printf("io_uring_queue_init_mem (SQPOLL|NO_MMAP) FAILED: %s\n", strerror(-r)); return 1; }
  printf("  ring: %d bytes of our memory used, flags 0x%x%s\n", r, prm.flags,
         (prm.flags & IORING_SETUP_NO_SQARRAY) ? " (NO_SQARRAY)" : " (with SQ array)");
  if (ring.sq.array) for (unsigned i = 0; i < ring.sq.ring_entries; ++i) ring.sq.array[i] = i;   // identity map

  uint8_t* buf; CK(cudaHostAlloc((void**)&buf, (size_t)NSLOT * BS, cudaHostAllocMapped));
  iovec iov{buf, (size_t)NSLOT * BS};
  if ((r = io_uring_register_buffers(&ring, &iov, 1)) < 0) { printf("register_buffers: %s\n", strerror(-r)); return 1; }
  if ((r = io_uring_register_files(&ring, &fd, 1)) < 0) { printf("register_files: %s\n", strerror(-r)); return 1; }

  CK(cudaHostRegister(rmem, ring_mem, cudaHostRegisterMapped));
  uint8_t* rdev; CK(cudaHostGetDevicePointer((void**)&rdev, rmem, 0));
  auto D = [&](void* h) { return (void*)(rdev + ((uint8_t*)h - (uint8_t*)rmem)); };
  Ring dr;
  dr.sq_head = (unsigned*)D(ring.sq.khead); dr.sq_tail = (unsigned*)D(ring.sq.ktail);
  dr.sqes = (io_uring_sqe*)D(ring.sq.sqes); dr.sq_mask = ring.sq.ring_mask; dr.sq_entries = ring.sq.ring_entries;
  dr.cq_head = (unsigned*)D(ring.cq.khead); dr.cq_tail = (unsigned*)D(ring.cq.ktail);
  dr.cqes = (io_uring_cqe*)D(ring.cq.cqes); dr.cq_mask = ring.cq.ring_mask;
  dr.buf_host_va = (uint64_t)buf;

  Sh* sh; CK(cudaHostAlloc((void**)&sh, sizeof(Sh), cudaHostAllocMapped));
  Sh* dsh; CK(cudaHostGetDevicePointer((void**)&dsh, sh, 0));
  uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t)time(nullptr);
  auto xs = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
  off_t nblk = st.st_size / BS;

  std::vector<uint64_t> offA(NA); for (auto& o : offA) o = (xs() % nblk) * BS;
  std::vector<double> latA; double sA; int wA;
  printf("\nTest A: QD1, %d reads of 4 KB, submitted and completed by ONE GPU thread\n", NA);
  bool okA = run("A", ring, dr, sh, dsh, offA, NA, 1, NSLOT, latA, sA, wA);
  if (!latA.empty()) {
    std::vector<double> v(latA.begin() + std::min<size_t>(50, latA.size() - 1), latA.end());
    printf("  latency (us): p50 %.1f  p99 %.1f  p99.9 %.1f  max %.1f   (G4 sqpoll QD1: 49.0)\n",
           pct(v, 50), pct(v, 99), pct(v, 99.9), pct(v, 100));
  }

  if (okA) {
    unsigned long long* d_out; CK(cudaMalloc((void**)&d_out, 8 * NA)); CK(cudaMemset(d_out, 0, 8 * NA));
    uint64_t* bdev; CK(cudaHostGetDevicePointer((void**)&bdev, buf, 0));
    gpu_sum<<<NA, 128>>>(bdev, d_out); CK(cudaDeviceSynchronize());
    std::vector<unsigned long long> g(NA); CK(cudaMemcpy(g.data(), d_out, 8 * NA, cudaMemcpyDeviceToHost));
    uint8_t* ref; if (posix_memalign((void**)&ref, BS, BS)) return 1;
    int bad = 0;
    for (int i = 0; i < NA; ++i) {
      if (pread(fd_ref, ref, BS, offA[i]) != (ssize_t)BS) { bad = -1; break; }
      uint64_t s = 0; for (size_t j = 0; j < BS / 8; ++j) s += mix(((uint64_t*)ref)[j], j);
      if (s != g[i]) ++bad;
    }
    printf("  data: %d of %d blocks differ from pread() reference\n", bad, NA);
    okA = okA && bad == 0;
    free(ref); CK(cudaFree(d_out));
  }

  std::vector<uint64_t> offB(NB); for (auto& o : offB) o = (xs() % nblk) * BS;
  std::vector<double> latB; double sB; int wB;
  printf("\nTest B: QD%d, %d reads of 4 KB, ONE GPU thread\n", QB, NB);
  bool okB = run("B", ring, dr, sh, dsh, offB, NB, QB, 256, latB, sB, wB);
  if (okB) printf("  throughput: %.0f IOPS   latency p50 %.1f us  p99 %.1f us   (G4 sqpoll QD16 1 job: 220798 IOPS, 72 us)\n",
                  NB / sB, pct(latB, 50), pct(latB, 99));

  printf("\nG5 verdict: %s\n", (okA && okB) ? "PASS (a GPU thread can drive a standard io_uring on its own)" : "FAIL (see above)");

  io_uring_unregister_files(&ring); io_uring_unregister_buffers(&ring);
  io_uring_queue_exit(&ring);                 // closes the ring: SQ thread exits, pages unpinned
  CK(cudaHostUnregister(rmem)); munmap(rmem, ring_mem);
  CK(cudaFreeHost(buf)); CK(cudaFreeHost(sh)); close(fd); close(fd_ref);
  return 0;
}
