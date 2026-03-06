#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <omp.h>
#include <sys/time.h>
#include <assert.h>
#include <vector>
#include <sstream>
#include <string>

#include <sched.h>
#include <pthread.h>

#define NUM_THREADS     1
#define N 512
#define ITERATION 10

#define NB_PHYSICAL_CORES 20 // total number or physical cores
#define CORE_SIBLING 20

std::vector<int> core_map =  {
  0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19
};
 
void *thread_task(void *argument)
{
  int tid;
  tid = *((int *) argument);

  cpu_set_t cpu_set, cpu_set_verify;
  CPU_ZERO(&cpu_set);
  CPU_ZERO(&cpu_set_verify);
  int nb_cores_per_thread = NB_PHYSICAL_CORES / NUM_THREADS;

  // set affinity
  // for (int i = tid * nb_cores_per_thread; i < (tid + 1) * nb_cores_per_thread; i++) {
  //   CPU_SET(core_map[i], &cpu_set);
  //   CPU_SET(core_map[i] + CORE_SIBLING, &cpu_set);
  // }
  // pthread_t thread = pthread_self();
  // int ret_val = 1;
  // ret_val = pthread_setaffinity_np(thread, sizeof(cpu_set_t), &cpu_set);
  // assert(ret_val == 0);
  
  // // print affinity
  // ret_val = pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpu_set_verify);
  // assert(ret_val == 0);
  // std::stringstream ss;
  // for (int i = 0; i < NB_PHYSICAL_CORES * 2; i++) {
  //   if (CPU_ISSET(i, &cpu_set_verify)) {
  //     ss << i << ",";
  //   }
  // }
  // printf("Thread %d, bind to core %s\n", tid, ss.str().c_str());


  // omp_set_dynamic(0);
  // omp_set_num_threads(nb_cores_per_thread);

  #pragma omp parallel num_threads(4)
  {
    int omp_tid = omp_get_thread_num();
    int omp_nb_threads = omp_get_num_threads();
    // cpu_set_t omp_cpu_set;
    // CPU_ZERO(&omp_cpu_set);
    int core_id = tid * nb_cores_per_thread + omp_tid;
    // CPU_SET(core_map[core_id], &omp_cpu_set);
    // int s = sched_setaffinity(0, sizeof(cpu_set_t), &omp_cpu_set);
    // kmp_affinity_mask_t mask;
    // kmp_create_affinity_mask(&mask); 
    // kmp_set_affinity_mask_proc(core_map[core_id], &mask);
    // int s = kmp_set_affinity(&mask);
    printf("tid %d, omp tid %d set to %d, num omp threads %d\n", tid, omp_tid, core_map[core_id], omp_nb_threads);
    // assert(s == 0);
  }
 
  return NULL;
}
 
int main(void)
{
  pthread_t threads[NUM_THREADS];
  int thread_args[NUM_THREADS];
  int rc, i;

  /* create all threads */
  for (i=0; i<NUM_THREADS; ++i) {
    thread_args[i] = i;
    rc = pthread_create(&threads[i], NULL, thread_task, (void *) &thread_args[i]);
    assert(0 == rc);
  }

  /* wait for all threads to complete */
  for (i=0; i<NUM_THREADS; ++i) {
    rc = pthread_join(threads[i], NULL);
    assert(0 == rc);
  }

  return 0;
}