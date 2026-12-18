#include <cuda/atomic>
#include <cuda_runtime.h>
#include <liburing.h>
#include <fcntl.h>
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

static const size_t MB = 1 << 20;
static const size_t SPAN = 256 * MB;            // host & device data buffers
static const size_t FLUSH = 128 * MB;           // > L2 (64 MB) to evict it

__device__ __forceinline__ uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__host__ __device__ inline uint64_t mix(uint64_t w, uint64_t i) {
  uint64_t x = w ^ (i * 0x9E3779B97F4A7C15ull); x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29; return x;
}
static double now_us() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static double pct(std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[(size_t)(p / 100 * (v.size() - 1))]; }
static void wait_kernel(double limit_s, const char* what) {
  double t0 = now_us(); cudaError_t q;
  while ((q = cudaStreamQuery(0)) == cudaErrorNotReady) {
    if (now_us() - t0 > limit_s * 1e6) { fprintf(stderr, "%s did not finish in %.0f s, exiting\n", what, limit_s); exit(2); }
    usleep(100);
  }
  CK(q);
}

// One CUDA block reads `reps` consecutive blocks of `bytes` from src (+region), timing each.
__global__ void read_blocks(const uint4* src, size_t bytes, int reps, uint32_t* t_out, unsigned long long* sink) {
  uint64_t acc = 0; __shared__ uint64_t t0;
  const size_t n16 = bytes / 16;
  for (int r = 0; r < reps; ++r) {
    const uint4* p = src + (size_t)r * n16;
    __syncthreads();
    if (threadIdx.x == 0) t0 = gtimer();
    __syncthreads();
    uint64_t s = 0;
    for (size_t k = threadIdx.x; k < n16; k += blockDim.x) { uint4 v = p[k]; s += v.x ^ v.y ^ v.z ^ v.w; }
    acc += s;
    __syncthreads();                         
    if (threadIdx.x == 0) t_out[r] = (uint32_t)(gtimer() - t0);
  }
  atomicAdd(sink, (unsigned long long)acc);
}
__global__ void stream_read(const uint4* src, size_t n16, unsigned long long* sink) {
  uint64_t s = 0;
  for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < n16; k += (size_t)gridDim.x * blockDim.x) {
    uint4 v = src[k]; s += v.x ^ v.y ^ v.z ^ v.w;
  }
  if (s == 0x12345) atomicAdd(sink, 1ull);   // keep the loads alive
}

static void partA() {
  printf("=== Part A: consume one block -- in place (zero-copy) vs memcpy + read from GPU memory ===\n");
  uint8_t* hb; CK(cudaHostAlloc((void**)&hb, SPAN, cudaHostAllocMapped));
  for (size_t i = 0; i < SPAN / 8; ++i) ((uint64_t*)hb)[i] = mix(i, 7);
  uint8_t *hb_dev, *db, *fl; CK(cudaHostGetDevicePointer((void**)&hb_dev, hb, 0));
  CK(cudaMalloc((void**)&db, SPAN)); CK(cudaMalloc((void**)&fl, FLUSH));
  uint32_t* d_t; CK(cudaMalloc((void**)&d_t, 4096 * 4));
  unsigned long long* sink; CK(cudaMalloc((void**)&sink, 8));
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

  struct Sz { size_t bytes; int reps; } sizes[] = {{4096, 1000}, {16384, 1000}, {65536, 500}, {262144, 200}};

  stream_read<<<512, 256>>>((const uint4*)db, FLUSH / 16, sink); wait_kernel(20, "warm-up");
  stream_read<<<512, 256>>>((const uint4*)fl, FLUSH / 16, sink); wait_kernel(20, "warm-up");

  double inplace50[4], inplace99[4], mc50[4], mc99[4], dev50[4];
  for (int k = 0; k < 4; ++k) {     
    read_blocks<<<1, 256>>>((const uint4*)(hb_dev + k * 64 * MB), sizes[k].bytes, sizes[k].reps, d_t, sink);
    wait_kernel(20, "read_blocks host");
    std::vector<uint32_t> t(sizes[k].reps); CK(cudaMemcpy(t.data(), d_t, 4 * t.size(), cudaMemcpyDeviceToHost));
    std::vector<double> v(t.begin() + 5, t.end());
    inplace50[k] = pct(v, 50) / 1e3; inplace99[k] = pct(v, 99) / 1e3;
  }
  for (int k = 0; k < 4; ++k) {        
    std::vector<double> v;
    for (int r = 0; r < 300; ++r) {
      size_t off = k * 64 * MB + (size_t)(r % sizes[k].reps) * sizes[k].bytes;
      double t0 = now_us();
      CK(cudaMemcpyAsync(db + off, hb + off, sizes[k].bytes, cudaMemcpyHostToDevice, s));
      CK(cudaStreamSynchronize(s));
      if (r >= 5) v.push_back(now_us() - t0);
    }
    mc50[k] = pct(v, 50); mc99[k] = pct(v, 99);
  }
  CK(cudaMemcpy(db, hb, SPAN, cudaMemcpyHostToDevice));
  for (int k = 0; k < 4; ++k) {         
    stream_read<<<512, 256>>>((const uint4*)fl, FLUSH / 16, sink); wait_kernel(20, "flush");
    read_blocks<<<1, 256>>>((const uint4*)(db + k * 64 * MB), sizes[k].bytes, sizes[k].reps, d_t, sink);
    wait_kernel(20, "read_blocks device");
    std::vector<uint32_t> t(sizes[k].reps); CK(cudaMemcpy(t.data(), d_t, 4 * t.size(), cudaMemcpyDeviceToHost));
    std::vector<double> v(t.begin() + 5, t.end());
    dev50[k] = pct(v, 50) / 1e3;
  }
  printf("\n  block   in-place p50/p99 (us)   memcpy p50/p99 (us)   GPU-mem read p50 (us)   copy total p50   reuse break-even\n");
  for (int k = 0; k < 4; ++k) {
    double total = mc50[k] + dev50[k];
    char be[64];
    if (inplace50[k] <= dev50[k]) snprintf(be, sizeof be, "never (in place always wins)");
    else snprintf(be, sizeof be, "copy wins if read > %.1f times", mc50[k] / (inplace50[k] - dev50[k]));
    printf("  %4zu KB   %8.2f / %-8.2f      %8.2f / %-8.2f     %8.2f                %8.2f        %s\n",
           sizes[k].bytes / 1024, inplace50[k], inplace99[k], mc50[k], mc99[k], dev50[k], total, be);
  }

  // peak bandwidths
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); float ms;
  CK(cudaEventRecord(e0)); stream_read<<<1024, 256>>>((const uint4*)hb_dev, SPAN / 16, sink); CK(cudaEventRecord(e1));
  wait_kernel(20, "bw host"); CK(cudaEventElapsedTime(&ms, e0, e1)); double bw_in = SPAN / (ms * 1e-3) / 1e9;
  CK(cudaEventRecord(e0)); CK(cudaMemcpyAsync(db, hb, SPAN, cudaMemcpyHostToDevice, 0)); CK(cudaEventRecord(e1));
  wait_kernel(20, "bw memcpy"); CK(cudaEventElapsedTime(&ms, e0, e1)); double bw_mc = SPAN / (ms * 1e-3) / 1e9;
  CK(cudaEventRecord(e0)); stream_read<<<1024, 256>>>((const uint4*)db, SPAN / 16, sink); CK(cudaEventRecord(e1));
  wait_kernel(20, "bw device"); CK(cudaEventElapsedTime(&ms, e0, e1)); double bw_dev = SPAN / (ms * 1e-3) / 1e9;
  printf("\n  peak bandwidth (256 MB): GPU reads host memory in place %.1f GB/s | memcpy H2D %.1f GB/s | GPU reads its own memory %.1f GB/s\n",
         bw_in, bw_mc, bw_dev);

  CK(cudaStreamDestroy(s)); CK(cudaFree(db)); CK(cudaFree(fl)); CK(cudaFree(d_t)); CK(cudaFree(sink)); CK(cudaFreeHost(hb));
}

struct alignas(64) L { uint64_t v; char pad[56]; };
struct Sh { L flag, ack, sum, abort, status; };  
enum LoadKind { PLAIN = 0, VOLATILE = 1, RELAXED_SYS = 2 };

__global__ void persistent(Sh* sh, uint64_t* slot, int rounds, int kind) {
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> flag(sh->flag.v), ack(sh->ack.v), abrt(sh->abort.v);
  __shared__ uint64_t part[8]; __shared__ int stop;
  for (int r = 1; r <= rounds; ++r) {
    if (threadIdx.x == 0) {
      stop = 0; uint64_t t0 = gtimer();
      while (flag.load(cuda::memory_order_acquire) != (uint64_t)r) {
        if (abrt.load(cuda::memory_order_relaxed)) { stop = 3; break; }
        if (gtimer() - t0 > 200000000ull) { abrt.store(2, cuda::memory_order_relaxed); stop = 2; break; }
      }
    }
    __syncthreads();
    if (stop) { if (threadIdx.x == 0) sh->status.v = stop; return; }
    uint64_t s = 0;
    for (unsigned j = threadIdx.x; j < 512; j += blockDim.x) {
      uint64_t w;
      if (kind == PLAIN) w = slot[j];
      else if (kind == VOLATILE) w = ((volatile uint64_t*)slot)[j];
      else w = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(slot[j]).load(cuda::memory_order_relaxed);
      s += mix(w, j);
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
      uint64_t t = 0; for (int w = 0; w < (int)(blockDim.x / 32); ++w) t += part[w];
      *(volatile uint64_t*)&sh->sum.v = t;
      ack.store(r, cuda::memory_order_release);
    }
  }
  if (threadIdx.x == 0) sh->status.v = 1;
}

static void partB(const char* path) {
  printf("\n=== Part B: a RUNNING kernel re-reads the same 4 KB slot after new data arrives ===\n");
  int fd = open(path, O_RDONLY | O_DIRECT); if (fd < 0) { perror("open"); exit(1); }
  struct stat st; fstat(fd, &st); off_t nblk = st.st_size / 4096;
  Sh* sh; CK(cudaHostAlloc((void**)&sh, sizeof(Sh), cudaHostAllocMapped));
  uint64_t* slot; CK(cudaHostAlloc((void**)&slot, 4096, cudaHostAllocMapped));
  Sh* dsh; uint64_t* dslot; CK(cudaHostGetDevicePointer((void**)&dsh, sh, 0)); CK(cudaHostGetDevicePointer((void**)&dslot, slot, 0));
  io_uring ring; if (io_uring_queue_init(8, &ring, 0) < 0) { printf("io_uring init failed\n"); exit(1); }
  iovec iov{slot, 4096};
  if (io_uring_register_buffers(&ring, &iov, 1) < 0) { printf("register_buffers failed\n"); exit(1); }
  uint64_t rng = 0x2545F4914F6CDD1Dull ^ (uint64_t)time(nullptr);
  auto xs = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };

  const int R = 2000;
  const char* kn[] = {"plain loads   ", "volatile loads", "relaxed.sys   "};
  const char* sn[] = {"SSD DMA (io_uring)", "CPU stores        "};
  printf("  %-15s %-19s  rounds  stale  round-trip p50 (us)\n", "GPU load kind", "how data arrives");
  for (int kind = 0; kind < 3; ++kind)
    for (int src = 0; src < 2; ++src) {
      memset(sh, 0, sizeof(Sh));
      persistent<<<1, 256>>>(dsh, dslot, R, kind); CK(cudaGetLastError());
      int stale = 0, done = 0; std::vector<double> rt;
      for (int r = 1; r <= R; ++r) {
        if (src == 0) {                                   // DMA from the SSD into the slot
          io_uring_sqe* sqe = io_uring_get_sqe(&ring);
          io_uring_prep_read_fixed(sqe, fd, slot, 4096, (off_t)(xs() % nblk) * 4096, 0);
          io_uring_submit(&ring);
          io_uring_cqe* cqe; __kernel_timespec ts{1, 0};
          if (io_uring_wait_cqe_timeout(&ring, &cqe, &ts) < 0 || cqe->res != 4096) { printf("  io_uring read failed\n"); sh->abort.v = 1; break; }
          io_uring_cqe_seen(&ring, cqe);
        } else {                                          // CPU writes new data
          for (int j = 0; j < 512; ++j) ((volatile uint64_t*)slot)[j] = xs();
        }
        uint64_t expect = 0; for (int j = 0; j < 512; ++j) expect += mix(((volatile uint64_t*)slot)[j], j);
        double t0 = now_us();
        __atomic_store_n(&sh->flag.v, (uint64_t)r, __ATOMIC_RELEASE);
        while (__atomic_load_n(&sh->ack.v, __ATOMIC_ACQUIRE) != (uint64_t)r) {
          if (now_us() - t0 > 1e6 || sh->abort.v) { printf("  timeout/abort at round %d\n", r); sh->abort.v = 1; goto end; }
        }
        rt.push_back(now_us() - t0);
        if (*(volatile uint64_t*)&sh->sum.v != expect) ++stale;
        ++done;
      }
    end:
      wait_kernel(20, "persistent");
      printf("  %-15s %-19s  %6d  %5d  %8.2f%s\n", kn[kind], sn[src], done, stale, rt.empty() ? 0 : pct(rt, 50),
             (done == R && sh->status.v == 1) ? "" : "   (incomplete!)");
    }
  io_uring_unregister_buffers(&ring); io_uring_queue_exit(&ring); close(fd);
  CK(cudaFreeHost(sh)); CK(cudaFreeHost(slot));
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <test file on local NVMe>\n", argv[0]); return 1; }
  if (strncmp(argv[1], "/dev/", 5) == 0) { fprintf(stderr, "refusing a device\n"); return 1; }
  struct stat st; if (stat(argv[1], &st) || !S_ISREG(st.st_mode)) { fprintf(stderr, "not a regular file\n"); return 1; }
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(8, &set); sched_setaffinity(0, sizeof set, &set);
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("G2 | GPU %s | L2 %d MB | CPU pinned to 8\n\n", p.name, p.l2CacheSize >> 20);
  partA();
  partB(argv[1]);
  return 0;
}
