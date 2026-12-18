
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static const uint64_t MAGIC_G = 0x9E3779B97F4A7C15ull;  // GPU payload key
static const uint64_t MAGIC_C = 0xC2B2AE3D27D4EB4Full;  // CPU payload key

struct alignas(64) Line { uint64_t v; char pad[56]; };
struct Shared {
  Line ping;       // GPU -> CPU: sequence number i
  Line pong;       // CPU -> GPU: sequence number i
  Line payload_g;  // written by GPU before ping   (i * MAGIC_G)
  Line payload_c;  // written by CPU before pong   (i ^ MAGIC_C)
  Line abort;      // 1 = CPU gave up, 2 = GPU gave up
  Line gpu_status; // 0 = running, 1 = done OK, 2 = GPU timeout, 3 = saw CPU abort
  Line gpu_bad_payload;
  Line gpu_fail_iter;
};

struct Rec { uint64_t t0, t1, cycles; };  

__device__ __forceinline__ uint64_t gtimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void timer_resolution(uint64_t* out) {
  uint64_t best = ~0ull, prev = gtimer();
  for (int k = 0; k < 20000; ++k) {
    uint64_t t = gtimer();
    if (t != prev) { best = min(best, t - prev); prev = t; }
  }
  *out = best;
}

__global__ void pingpong(Shared* sh, Rec* rec, int n, uint64_t timeout_ns,
                         uint64_t first_timeout_ns) {
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> ping(sh->ping.v);
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> pong(sh->pong.v);
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> abrt(sh->abort.v);
  volatile uint64_t* pay_g = &sh->payload_g.v;
  volatile uint64_t* pay_c = &sh->payload_c.v;
  uint64_t bad = 0;

  for (uint64_t i = 1; i <= (uint64_t)n; ++i) {
    *pay_g = i * MAGIC_G;                       
    uint64_t t0 = gtimer();
    long long c0 = clock64();
    ping.store(i, cuda::memory_order_release);  

    uint64_t lim = (i == 1) ? first_timeout_ns : timeout_ns;
    while (pong.load(cuda::memory_order_acquire) != i) {
      if (abrt.load(cuda::memory_order_relaxed)) {
        sh->gpu_fail_iter.v = i; sh->gpu_status.v = 3; return;
      }
      if (gtimer() - t0 > lim) {
        abrt.store(2, cuda::memory_order_relaxed);
        sh->gpu_fail_iter.v = i; sh->gpu_status.v = 2; return;
      }
    }
    long long c1 = clock64();
    uint64_t t1 = gtimer();
    if (*pay_c != (i ^ MAGIC_C)) ++bad;        
    rec[i - 1] = {t0, t1, (uint64_t)(c1 - c0)};
  }
  sh->gpu_bad_payload.v = bad;
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(sh->gpu_status.v)
      .store(1, cuda::memory_order_release);
}

static inline uint64_t now_ns(clockid_t c) {
  timespec ts; clock_gettime(c, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static double pct(std::vector<double>& v, double p) {  
  if (v.empty()) return 0;
  size_t k = (size_t)(p / 100.0 * (v.size() - 1) + 0.5);
  return v[std::min(k, v.size() - 1)];
}

int main(int argc, char** argv) {
  int n = 100000, warm = 1000, cpu = 8;
  const char* csv = nullptr;
  int opt;
  while ((opt = getopt(argc, argv, "n:w:c:o:")) != -1) {
    if (opt == 'n') n = atoi(optarg);
    else if (opt == 'w') warm = atoi(optarg);
    else if (opt == 'c') cpu = atoi(optarg);
    else if (opt == 'o') csv = optarg;
    else { fprintf(stderr, "usage: %s [-n iters] [-w warmup] [-c cpu] [-o file.csv]\n", argv[0]); return 1; }
  }
  if (n < 1 || n > 10000000 || warm < 0 || warm >= n) { fprintf(stderr, "bad -n/-w\n"); return 1; }

  // Pin this thread (the CPU responder) to one P-core.
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
  if (sched_setaffinity(0, sizeof(set), &set) != 0) perror("sched_setaffinity (continuing)");

  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s (sm_%d%d)   CPU responder pinned to cpu %d   iterations %d (warm-up %d)\n",
         prop.name, prop.major, prop.minor, cpu, n, warm);

  Shared* sh = nullptr;
  CK(cudaHostAlloc((void**)&sh, sizeof(Shared), cudaHostAllocMapped));
  memset(sh, 0, sizeof(Shared));
  Shared* d_sh = nullptr;
  CK(cudaHostGetDevicePointer((void**)&d_sh, sh, 0));
  Rec* d_rec = nullptr;
  CK(cudaMalloc((void**)&d_rec, sizeof(Rec) * n));
  uint64_t* d_res = nullptr;
  CK(cudaMalloc((void**)&d_res, sizeof(uint64_t)));


  timer_resolution<<<1, 1>>>(d_res);
  CK(cudaGetLastError()); 
  CK(cudaDeviceSynchronize());
  uint64_t res_ns = 0; 
  CK(cudaMemcpy(&res_ns, d_res, 8, cudaMemcpyDeviceToHost));

  std::vector<uint64_t> tc(n, 0);   
  uint64_t cpu_bad_payload = 0, cpu_unexpected = 0;
  const uint64_t TIMEOUT = 100000000ull;       
  const uint64_t FIRST_TIMEOUT = 2000000000ull; 

  pingpong<<<1, 1>>>(d_sh, d_rec, n, TIMEOUT, FIRST_TIMEOUT);
  CK(cudaGetLastError());

  int cpu_status = 1;  
  uint64_t cpu_fail_iter = 0;
  for (uint64_t i = 1; i <= (uint64_t)n; ++i) {
    uint64_t start = now_ns(CLOCK_MONOTONIC_RAW);
    uint64_t lim = (i == 1) ? FIRST_TIMEOUT : TIMEOUT;
    uint64_t p;
    while ((p = __atomic_load_n(&sh->ping.v, __ATOMIC_ACQUIRE)) != i) {
      if (p != i - 1) { ++cpu_unexpected; }           
      if (__atomic_load_n(&sh->abort.v, __ATOMIC_RELAXED)) { cpu_status = 3; cpu_fail_iter = i; goto done; }
      if (now_ns(CLOCK_MONOTONIC_RAW) - start > lim) {
        __atomic_store_n(&sh->abort.v, 1, __ATOMIC_RELAXED);
        cpu_status = 2; cpu_fail_iter = i; goto done;
      }
      _mm_pause();
    }
    tc[i - 1] = now_ns(CLOCK_REALTIME);
    if (*(volatile uint64_t*)&sh->payload_g.v != i * MAGIC_G) ++cpu_bad_payload;
    *(volatile uint64_t*)&sh->payload_c.v = i ^ MAGIC_C; 
    __atomic_store_n(&sh->pong.v, i, __ATOMIC_RELEASE);   
  }
done:

  {
    uint64_t start = now_ns(CLOCK_MONOTONIC_RAW);
    cudaError_t q;
    while ((q = cudaStreamQuery(0)) == cudaErrorNotReady) {
      if (now_ns(CLOCK_MONOTONIC_RAW) - start > 10000000000ull) {
        __atomic_store_n(&sh->abort.v, 1, __ATOMIC_RELAXED);
        fprintf(stderr, "kernel did not finish within 10 s; exiting (driver will clean up)\n");
        return 2;
      }
      usleep(1000);
    }
    CK(q);
  }

  uint64_t gstat = sh->gpu_status.v;
  printf("globaltimer resolution: %llu ns\n", (unsigned long long)res_ns);
  if (gstat != 1 || cpu_status != 1) {
    printf("FAILED: gpu_status=%llu (fail iter %llu), cpu_status=%d (fail iter %llu)\n",
           (unsigned long long)gstat, (unsigned long long)sh->gpu_fail_iter.v,
           cpu_status, (unsigned long long)cpu_fail_iter);
    printf("  (status 2 = that side timed out, 3 = it saw the other side abort)\n");
    return 3;
  }

  std::vector<Rec> rec(n);
  CK(cudaMemcpy(rec.data(), d_rec, sizeof(Rec) * n, cudaMemcpyDeviceToHost));

  double span_ns = (double)(rec[n - 1].t1 - rec[warm].t0);
  double span_cyc = 0;
  for (int i = warm; i < n; ++i) span_cyc += rec[i].cycles;
  double sum_rtt_gt = 0;
  for (int i = warm; i < n; ++i) sum_rtt_gt += (double)(rec[i].t1 - rec[i].t0);
  double cyc_per_ns = span_cyc / sum_rtt_gt;  

  std::vector<double> rtt_gt, rtt_cyc, theta;
  for (int i = warm; i < n; ++i) {
    rtt_gt.push_back((double)(rec[i].t1 - rec[i].t0));
    rtt_cyc.push_back(rec[i].cycles / cyc_per_ns);
    double mid = 0.5 * ((double)rec[i].t0 + (double)rec[i].t1);
    theta.push_back((double)tc[i] - mid);
  }

  int m = std::min<int>(1000, (int)theta.size() / 2);
  std::vector<double> th_a(theta.begin(), theta.begin() + m), th_b(theta.end() - m, theta.end());
  std::sort(th_a.begin(), th_a.end()); std::sort(th_b.begin(), th_b.end());
  double drift = pct(th_b, 50) - pct(th_a, 50);

  std::vector<double> s1 = rtt_gt, s2 = rtt_cyc, s3 = theta;
  std::sort(s1.begin(), s1.end()); std::sort(s2.begin(), s2.end()); std::sort(s3.begin(), s3.end());
  double mean = 0; for (double x : rtt_cyc) mean += x; mean /= rtt_cyc.size();

  printf("measured iterations: %zu   wall time: %.1f ms   SM clock ~ %.2f GHz\n",
         rtt_cyc.size(), span_ns / 1e6, cyc_per_ns);
  printf("\nRTT GPU->CPU->GPU (ns)      p50       p99     p99.9       max\n");
  printf("  from clock64        %9.0f %9.0f %9.0f %9.0f   (mean %.0f)\n",
         pct(s2, 50), pct(s2, 99), pct(s2, 99.9), s2.back(), mean);
  printf("  from globaltimer    %9.0f %9.0f %9.0f %9.0f\n",
         pct(s1, 50), pct(s1, 99), pct(s1, 99.9), s1.back());
  printf("\nCorrectness: GPU bad payloads %llu   CPU bad payloads %llu   CPU unexpected flag values %llu\n",
         (unsigned long long)sh->gpu_bad_payload.v, (unsigned long long)cpu_bad_payload,
         (unsigned long long)cpu_unexpected);
  printf("\nClock offset theta = t_cpu(REALTIME) - t_gpu(globaltimer) (ns)\n");
  printf("  median %.0f   p1 %.0f   p99 %.0f   spread(p99-p1) %.0f   drift over run %.0f\n",
         pct(s3, 50), pct(s3, 1), pct(s3, 99), pct(s3, 99) - pct(s3, 1), drift);

  if (csv) {
    FILE* f = fopen(csv, "w");
    if (!f) { perror("fopen csv"); }
    else {
      fprintf(f, "iter,gpu_t0_ns,gpu_t1_ns,rtt_cycles,cpu_t_ns\n");
      for (int i = 0; i < n; ++i)
        fprintf(f, "%d,%llu,%llu,%llu,%llu\n", i + 1, (unsigned long long)rec[i].t0,
                (unsigned long long)rec[i].t1, (unsigned long long)rec[i].cycles,
                (unsigned long long)tc[i]);
      fclose(f);
      printf("\nper-iteration data written to %s\n", csv);
    }
  }

  CK(cudaFree(d_rec)); CK(cudaFree(d_res)); CK(cudaFreeHost(sh));
  return 0;
}
