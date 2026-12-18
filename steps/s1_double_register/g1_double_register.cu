#include <cuda_runtime.h>
#include <liburing.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

static const size_t BS = 4096;          // block size
static const size_t NBLK = 4096;        // blocks per buffer -> 16 MB
static const size_t BUF = BS * NBLK;
static const unsigned QD = 64;          // reads in flight

// ---------- checksum (same code on CPU and GPU) ----------
__host__ __device__ inline uint64_t mix(uint64_t w, uint64_t i) {
  uint64_t x = w ^ (i * 0x9E3779B97F4A7C15ull);
  x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
  return x;
}
static uint64_t cpu_sum(const uint8_t* p) {
  const uint64_t* w = (const uint64_t*)p; uint64_t s = 0;
  for (size_t j = 0; j < BS / 8; ++j) s += mix(w[j], j);
  return s;
}
// One CUDA block (128 threads) per 4 KB data block, reading host memory directly.
__global__ void gpu_sum(const uint64_t* __restrict__ buf, unsigned long long* out) {
  const uint64_t* w = buf + (size_t)blockIdx.x * (BS / 8);
  uint64_t s = 0;
  for (unsigned j = threadIdx.x; j < BS / 8; j += blockDim.x) s += mix(w[j], j);
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(&out[blockIdx.x], (unsigned long long)s);
}

static double now_s() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t rng = 88172645463325252ull;
static uint64_t xorshift() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static bool cuda_ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { printf("    %s FAILED: %s\n", what, cudaGetErrorString(e)); cudaGetLastError(); return false; }
  return true;
}
static bool wait_gpu(double limit_s) {
  double t0 = now_s(); cudaError_t q;
  while ((q = cudaStreamQuery(0)) == cudaErrorNotReady) {
    if (now_s() - t0 > limit_s) { printf("    GPU did not finish in %.0f s\n", limit_s); return false; }
    usleep(200);
  }
  return cuda_ok(q, "kernel");
}

static bool uring_read(io_uring* ring, int fd, uint8_t* buf, const std::vector<off_t>& offs, bool fixed, double* secs) {
  size_t sub = 0, done = 0; unsigned inflight = 0; double t0 = now_s();
  while (done < offs.size()) {
    while (inflight < QD && sub < offs.size()) {
      io_uring_sqe* sqe = io_uring_get_sqe(ring);
      if (!sqe) break;
      if (fixed) io_uring_prep_read_fixed(sqe, fd, buf + sub * BS, BS, offs[sub], 0);
      else       io_uring_prep_read(sqe, fd, buf + sub * BS, BS, offs[sub]);
      io_uring_sqe_set_data64(sqe, sub);
      ++sub; ++inflight;
    }
    int r = io_uring_submit(ring);
    if (r < 0) { printf("    io_uring_submit: %s\n", strerror(-r)); return false; }
    io_uring_cqe* cqe; __kernel_timespec ts = {2, 0};
    r = io_uring_wait_cqe_timeout(ring, &cqe, &ts);
    if (r < 0) { printf("    wait_cqe: %s\n", strerror(-r)); return false; }
    unsigned head, n = 0; (void)head;
    io_uring_for_each_cqe(ring, head, cqe) {
      if (cqe->res != (int)BS) {
        printf("    read of block %llu returned %d (%s)\n", (unsigned long long)cqe->user_data,
               cqe->res, cqe->res < 0 ? strerror(-cqe->res) : "short read");
        io_uring_cq_advance(ring, n + 1); return false;
      }
      ++n;
    }
    io_uring_cq_advance(ring, n); done += n; inflight -= n;
  }
  *secs = now_s() - t0;
  return true;
}

struct Ctx { int fd, fd_ref; off_t nblocks_file; uint8_t* ref; unsigned long long* d_out; };

static bool round_check(Ctx& c, io_uring* ring, uint8_t* buf, const uint64_t* dbuf, bool fixed, int round) {
  std::vector<off_t> offs(NBLK);
  for (auto& o : offs) o = (off_t)(xorshift() % c.nblocks_file) * BS;

  double secs;
  if (!uring_read(ring, c.fd, buf, offs, fixed, &secs)) return false;

  std::vector<uint64_t> refsum(NBLK); std::set<uint64_t> distinct;
  for (size_t i = 0; i < NBLK; ++i) {
    if (pread(c.fd_ref, c.ref, BS, offs[i]) != (ssize_t)BS) { printf("    pread reference failed\n"); return false; }
    refsum[i] = cpu_sum(c.ref); distinct.insert(refsum[i]);
  }
  size_t cpu_bad = 0;
  for (size_t i = 0; i < NBLK; ++i) if (cpu_sum(buf + i * BS) != refsum[i]) ++cpu_bad;

  if (!cuda_ok(cudaMemset(c.d_out, 0, NBLK * 8), "cudaMemset")) return false;
  gpu_sum<<<NBLK, 128>>>(dbuf, c.d_out);
  if (!cuda_ok(cudaGetLastError(), "launch") || !wait_gpu(10)) return false;
  std::vector<unsigned long long> g(NBLK);
  if (!cuda_ok(cudaMemcpy(g.data(), c.d_out, NBLK * 8, cudaMemcpyDeviceToHost), "copy result")) return false;
  size_t gpu_bad = 0;
  for (size_t i = 0; i < NBLK; ++i) if (g[i] != refsum[i]) ++gpu_bad;

  printf("    round %d: %zu blocks in %.1f ms (%.0f IOPS) | distinct blocks %zu | CPU mismatches %zu | GPU mismatches %zu\n",
         round, NBLK, secs * 1e3, NBLK / secs, distinct.size(), cpu_bad, gpu_bad);
  if (distinct.size() < NBLK / 2) printf("    WARNING: many identical blocks, the check is weak (file content too uniform?)\n");
  return cpu_bad == 0 && gpu_bad == 0;
}

enum Kind { T1_CUDA_THEN_URING, T2_URING_THEN_CUDA, T3_CUDAHOSTALLOC, T4_NOFIXED };

static bool run_test(Ctx& c, Kind k) {
  const char* names[] = {
    "T1  mmap -> cudaHostRegister -> io_uring_register_buffers -> READ_FIXED",
    "T2  mmap -> io_uring_register_buffers -> cudaHostRegister -> READ_FIXED",
    "T3  cudaHostAlloc -> io_uring_register_buffers -> READ_FIXED",
    "T4  mmap -> cudaHostRegister -> plain READ (no fixed buffers)"};
  printf("\n%s\n", names[k]);

  io_uring ring; int r = io_uring_queue_init(QD * 2, &ring, 0);
  if (r < 0) { printf("    io_uring_queue_init: %s\n", strerror(-r)); return false; }

  uint8_t* buf = nullptr; bool cuda_reg = false, uring_reg = false, ok = false;
  bool fixed = (k != T4_NOFIXED);
  iovec iov;
  uint64_t* dbuf = nullptr;

  if (k == T3_CUDAHOSTALLOC) {
    if (!cuda_ok(cudaHostAlloc((void**)&buf, BUF, cudaHostAllocMapped), "cudaHostAlloc")) goto out;
  } else {
    void* p = mmap(nullptr, BUF, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { printf("    mmap: %s\n", strerror(errno)); goto out; }
    buf = (uint8_t*)p; memset(buf, 0, BUF);
  }
  iov.iov_base = buf; iov.iov_len = BUF;

  if (k == T1_CUDA_THEN_URING || k == T4_NOFIXED) {
    if (!cuda_ok(cudaHostRegister(buf, BUF, cudaHostRegisterMapped), "cudaHostRegister")) goto out;
    cuda_reg = true; printf("    cudaHostRegister: ok\n");
  }
  if (fixed) {
    r = io_uring_register_buffers(&ring, &iov, 1);
    if (r < 0) { printf("    io_uring_register_buffers FAILED: %s\n", strerror(-r)); goto out; }
    uring_reg = true; printf("    io_uring_register_buffers: ok\n");
  }
  if (k == T2_URING_THEN_CUDA) {
    if (!cuda_ok(cudaHostRegister(buf, BUF, cudaHostRegisterMapped), "cudaHostRegister")) goto out;
    cuda_reg = true; printf("    cudaHostRegister: ok\n");
  }
  if (!cuda_ok(cudaHostGetDevicePointer((void**)&dbuf, buf, 0), "cudaHostGetDevicePointer")) goto out;

  ok = round_check(c, &ring, buf, dbuf, fixed, 1) && round_check(c, &ring, buf, dbuf, fixed, 2);

out:
  if (uring_reg) io_uring_unregister_buffers(&ring);
  io_uring_queue_exit(&ring);
  if (cuda_reg) cudaHostUnregister(buf);
  if (buf) { if (k == T3_CUDAHOSTALLOC) cudaFreeHost(buf); else munmap(buf, BUF); }
  printf("    => %s\n", ok ? "PASS" : "FAIL");
  return ok;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <test file on local NVMe>\n", argv[0]); return 1; }
  const char* path = argv[1];
  if (strncmp(path, "/dev/", 5) == 0) { fprintf(stderr, "refusing to use a device\n"); return 1; }
  struct stat st;
  if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) { fprintf(stderr, "%s is not a regular file\n", path); return 1; }

  Ctx c;
  c.fd = open(path, O_RDONLY | O_DIRECT);
  c.fd_ref = open(path, O_RDONLY | O_DIRECT);
  if (c.fd < 0 || c.fd_ref < 0) { perror("open O_DIRECT"); return 1; }
  c.nblocks_file = st.st_size / BS;
  if (posix_memalign((void**)&c.ref, BS, BS) != 0) return 1;
  rng ^= (uint64_t)time(nullptr);

  cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
  printf("G1 double registration | GPU %s | file %s (%.1f GB) | %zu x %zu KB per round, QD %u\n",
         prop.name, path, st.st_size / 1e9, NBLK, BS / 1024, QD);
  if (!cuda_ok(cudaMalloc((void**)&c.d_out, NBLK * 8), "cudaMalloc")) return 1;

  bool r1 = run_test(c, T1_CUDA_THEN_URING);
  bool r2 = run_test(c, T2_URING_THEN_CUDA);
  bool r3 = run_test(c, T3_CUDAHOSTALLOC);
  bool r4 = run_test(c, T4_NOFIXED);

  printf("\nSUMMARY  T1 %s  T2 %s  T3 %s  T4 %s\n", r1 ? "PASS" : "FAIL", r2 ? "PASS" : "FAIL",
         r3 ? "PASS" : "FAIL", r4 ? "PASS" : "FAIL");
  printf("G1 verdict: %s\n", (r1 || r2 || r3) ? "GO (zero-copy SSD -> host buffer -> GPU works with fixed buffers)"
                                              : (r4 ? "PARTIAL (works only without fixed buffers)" : "NO-GO (needs a copy)"));
  cudaFree(c.d_out); free(c.ref); close(c.fd); close(c.fd_ref);
  return 0;
}
