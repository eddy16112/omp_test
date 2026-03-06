#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <omp.h>
#include <sys/time.h>
#include <assert.h>
#include <vector>
#include <sstream>
#include <string>
#include <math.h>
#include <limits>

#include <sched.h>
#include <pthread.h>

//#define USE_OPENBLAS
#define USE_OPENBLAS_OMP
#define USE_PTHREAD_AFFINITY
//#define USE_KMP_AFFINITY_WITHIN_PARALLEL
#define USE_SCHED_AFFINITY_WITHIN_PARALLEL

#if defined(USE_OPENBLAS) || defined(USE_OPENBLAS_OMP)
//#include <cblas.h>
#include <cblas.h>
//#include <blis.h>
#else
#include <mkl.h>
#endif

#define NUM_THREADS     4
#define N 2048
#define ITERATION 100

#define NB_PHYSICAL_CORES 20 // total number or physical cores
#define CORE_SIBLING 20

std::vector<int> core_map =  {
  0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
  20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39
};

// std::vector<int> core_map =  {
//   0, 2, 4, 6, 8, 1, 3, 5, 7, 9, 10, 12, 14, 16, 18, 11, 13, 15, 17, 19,
//   20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39
// };

double *mat_A[NUM_THREADS];
double *mat_B[NUM_THREADS];
double *mat_C[NUM_THREADS];
 
void *thread_task(void *argument)
{
  int tid;
  tid = *((int *) argument);

  cpu_set_t cpu_set, cpu_set_verify;
  CPU_ZERO(&cpu_set);
  CPU_ZERO(&cpu_set_verify);
  int nb_cores_per_thread = NB_PHYSICAL_CORES / NUM_THREADS;

  // set pthread affinity
#ifdef USE_PTHREAD_AFFINITY
  for (int i = tid * nb_cores_per_thread; i < (tid + 1) * nb_cores_per_thread; i++) {
    CPU_SET(core_map[i], &cpu_set);
    // CPU_SET(core_map[i] + CORE_SIBLING, &cpu_set);
  }
  pthread_t thread = pthread_self();
  int ret_val = 1;
  ret_val = pthread_setaffinity_np(thread, sizeof(cpu_set_t), &cpu_set);
  assert(ret_val == 0);
  
  // print affinity
  ret_val = pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpu_set_verify);
  assert(ret_val == 0);
  std::stringstream ss;
  for (int i = 0; i < NB_PHYSICAL_CORES * 2; i++) {
    if (CPU_ISSET(i, &cpu_set_verify)) {
      ss << i << ",";
    }
  }
  printf("Thread %d, bind to core %s\n", tid, ss.str().c_str());
#endif
  printf("nb_cores_per_thread %d\n", nb_cores_per_thread);

  //omp_set_num_threads(nb_cores_per_thread);
  //bli_thread_set_num_threads(nb_cores_per_thread);
// if (tid != 0) {
#ifdef USE_OPENBLAS
  openblas_set_num_threads(nb_cores_per_thread);
#else
  omp_set_dynamic(0);
  omp_set_num_threads(nb_cores_per_thread);
#ifdef USE_OPENBLAS_OMP
  openblas_set_num_threads(nb_cores_per_thread);
#endif
#endif

  // set affinity for omp
#if defined(USE_KMP_AFFINITY_WITHIN_PARALLEL) || defined(USE_SCHED_AFFINITY_WITHIN_PARALLEL)
  #pragma omp parallel
  {
    int omp_tid = omp_get_thread_num();
    int omp_nb_threads = omp_get_num_threads();
    int core_id = tid * nb_cores_per_thread + omp_tid;
#ifdef USE_KMP_AFFINITY_WITHIN_PARALLEL
    kmp_affinity_mask_t omp_cpu_set;
    kmp_create_affinity_mask(&omp_cpu_set); 
    kmp_set_affinity_mask_proc(core_map[core_id], &omp_cpu_set);
    // kmp_set_affinity_mask_proc(core_map[core_id] + CORE_SIBLING, &omp_cpu_set);
    int s = kmp_set_affinity(&omp_cpu_set);
#else
    cpu_set_t omp_cpu_set;
    CPU_ZERO(&omp_cpu_set);
    CPU_SET(core_map[core_id], &omp_cpu_set);
    int s = sched_setaffinity(0, sizeof(cpu_set_t), &omp_cpu_set);
#endif
    printf("pthread tid %d, omp tid %d set to %d\n", tid, omp_tid, core_map[core_id]);
    assert(s == 0);
  }
#endif

  double *A = (double*)malloc(sizeof(double) * N * N);
  double *B = (double*)malloc(sizeof(double) * N * N);
  double *C = (double*)malloc(sizeof(double) * N * N);

  double alpha = 1.0;
  double beta = 1.0;

  // warm up
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 
            N, N, N, alpha, 
            A, N, 
            B, N, 
            beta, C, N);

  for (int i = 0; i < N * N; i++) {
    A[i] = static_cast <double> (rand()) / static_cast <double> (RAND_MAX);
    B[i] = static_cast <double> (rand()) / static_cast <double> (RAND_MAX);
    C[i] = 1.0;
  }

  struct timeval tv;
  gettimeofday(&tv,NULL);
  double start_time_in_micros = 1000000 * tv.tv_sec + tv.tv_usec;

  for (int i = 0; i < ITERATION; i++) {
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 
                N, N, N, alpha, 
                A, N, 
                B, N, 
                beta, C, N);
  }

  gettimeofday(&tv,NULL);
  double end_time_in_micros = 1000000 * tv.tv_sec + tv.tv_usec;

  double duration = (end_time_in_micros - start_time_in_micros) / (double)ITERATION;

  double flops = 2 * (double)N * (double)N * (double)N / duration / 1e3;

  printf("thread %d, time %f us, gflops %f\n", tid, duration, flops);

  mat_A[tid] = A;
  mat_B[tid] = B;
  mat_C[tid] = C;
// }
 
  return NULL;
}

bool compare_double(double a, double b)
{
  return fabs(a - b) < std::numeric_limits<double>::epsilon();
}

 
int main(void)
{
  pthread_t threads[NUM_THREADS];
  int thread_args[NUM_THREADS];
  int rc, i;

  /* create all threads */
  for (i=0; i<NUM_THREADS; i++) {
    thread_args[i] = i;
    rc = pthread_create(&threads[i], NULL, thread_task, (void *) &thread_args[i]);
    assert(0 == rc);
  }

  /* wait for all threads to complete */
  for (i=0; i<NUM_THREADS; i++) {
    rc = pthread_join(threads[i], NULL);
    assert(0 == rc);
  }

  // verification
  for (int k=0; k<NUM_THREADS; k++) {
    printf("check result for thread %d\n", k);
    fflush(stdout);
    double *C = (double*)malloc(sizeof(double) * N * N);
    for (int i = 0; i < N * N; i++) {
      C[i] = 1.0;
    }
    double alpha = 1.0;
    double beta = 1.0;
    for (int i = 0; i < ITERATION; i++) {
      cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 
                N, N, N, alpha, 
                mat_A[k], N, 
                mat_B[k], N, 
                beta, C, N);
    }
    double *actual_C = mat_C[k];
    for (int i = 0; i < N*N; i++) {
      if (!compare_double(C[i], actual_C[i])) {
        printf("error: i %d, expected %f, actual %f\n", i, C[i], actual_C[i]);
        assert(0);
      }
    }
    free(C);
    free(mat_C[k]);
    free(mat_A[k]);
    free(mat_B[k]);
  }

  return 0;
}
