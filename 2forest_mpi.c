// 2forest_mpi.c
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>   // contains rand, exit/perror etc
#include <string.h>
#include <math.h>
#include <omp.h>
#include <time.h>
#include "load_csv.h"
#include "forest_model.h"

//error checker for non-blocking communication
#define MPI_CHECK(call)                                                    \
  do {                                                                      \
    int _err = (call);                                                      \
    if (_err != MPI_SUCCESS) {                                              \
      char _str[MPI_MAX_ERROR_STRING];                                      \
      int _len;                                                             \
      MPI_Error_string(_err, _str, &_len);                                  \
      fprintf(stderr, "MPI error at %s:%d: %s\n", __FILE__, __LINE__, _str);\
      MPI_Abort(MPI_COMM_WORLD, _err);                                      \
    }                                                                       \
  } while(0)
//timing macro
#define TIC(var)   var = MPI_Wtime()
#define TOC(var)   (MPI_Wtime() - var)
#define MAX_ITERS 5000
#define T_MIN     1.0       // min temperature of chains (1.0 is the true posterior)
#define T_MAX     5.0      // max temp to flatten out posterior modes to max
/* for Bayesian posterior averaging */
#define BURN_IN           1000
#define SAMPLE_INTERVAL   100
#define SAMPLE_FILE       "cold_chain_samples.bin"

#define NUM_CONTINUOUS 10   // number of continuous features in covtype (first columns)

//serialization timing numbers
static double sum_ser = 0.0, max_ser = 0.0;

void do_swap(int my_rank, int partner, int it, int size,
             int *swap_attempts, int *swap_success,
             Model *model, float *sendb, float *recvb,
             size_t P, double *T, double my_loss) {
    // exchange loss with non blocking sends/recvs
    double their_loss;
    
    MPI_Request reqs[4];
        MPI_CHECK( MPI_Irecv(&their_loss, 1, MPI_DOUBLE, partner, 0,
                             MPI_COMM_WORLD, &reqs[0]) );
        MPI_CHECK( MPI_Isend(&my_loss,     1, MPI_DOUBLE, partner, 0,
                             MPI_COMM_WORLD, &reqs[1]) );
    int idx = my_rank < partner ? my_rank : partner;
    swap_attempts[idx]++;

    // exchange parameters (non-blocking)
    //time the serialization
    double t_ser_start = MPI_Wtime();
    forest_serialize_f(model, sendb);
    double t_ser = MPI_Wtime() - t_ser_start;
    
    // accumulate per iteration stats on time!
    sum_ser += t_ser;
    if (t_ser > max_ser) max_ser = t_ser;
    
    MPI_CHECK( MPI_Irecv(recvb, P, MPI_FLOAT, partner, 1, MPI_COMM_WORLD, &reqs[2]) );
        MPI_CHECK( MPI_Isend(sendb, P, MPI_FLOAT, partner, 1, MPI_COMM_WORLD, &reqs[3]) );
    // wait for both loss + parameter exchanges to complete
    MPI_CHECK( MPI_Waitall(4, reqs, MPI_STATUSES_IGNORE) );
    // Metropolis test
    double d = (1.0/T[my_rank] - 1.0/T[partner])*(their_loss - my_loss);
    // compute the swap acceptance probability
        double p_acc = (d >= 0.0 ? 1.0 : exp(d));

        // only print for the nieghbour pairs, e.g. chains 1 and 2, 2 and 3, …
        if (idx >= 1 && idx < size-1 && it < 5) {
            // only 5 initial iterations for readability
            printf("[it=%4d] chain %d–%d:   d=%.4f   p_acc=%.4e   (ΔL=%.4f, Δβ=%.4f)\n",
                   it, idx, idx+1,
                   d, p_acc,
                   their_loss - my_loss,
                   (1.0/T[my_rank] - 1.0/T[partner]));
            fflush(stdout);
        }
    int do_swap = (d >= 0.0) || (drand48() < exp(d));
    if (do_swap) {
      swap_success[idx]++;
        if (my_rank < partner && idx >= 1 && idx < size-1 && it < 5) {
                printf("[it=%4d] chain %d–%d:  ACCEPTED swap (successes[%d]=%d)\n",
                        it, idx, idx+1, idx, swap_success[idx]);
                fflush(stdout);
              }
      forest_deserialize_f(model, recvb);
    }
    //swap acceptance by chain pair + iteration
    if (rank==0 && it % 100 == 0 && idx < size-1) {
      printf("ACC it=%d pair=%d–%d rate=%.3f\n",
             it, idx, idx+1,
             (double)swap_success[idx]/swap_attempts[idx]);
      fflush(stdout);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    double t_load, t_train, t_test;
    double sum_fwbw = 0.0, max_fwbw = 0.0;
    double sum_swap = 0.0, max_swap = 0.0;
    double t_train_elap, t_load_elap, t_test_elap;
    
    // we have (size-1) adjacent pairs: 0-1, 1-2, …, (size-2)-(size-1)
    int *swap_attempts = calloc(size-1, sizeof *swap_attempts);
    int *swap_success  = calloc(size-1, sizeof *swap_success);
    
    int *global_attempts = calloc(size-1, sizeof *global_attempts);
    int *global_success  = calloc(size-1, sizeof *global_success);

    if (!swap_attempts || !swap_success || !global_attempts || !global_success) MPI_Abort(MPI_COMM_WORLD,1);
    
    FILE *sample_file = NULL;
        if (rank == 0) {
            // truncate old sample file and keep it open for all writes
            sample_file = fopen(SAMPLE_FILE, "wb");
            if (!sample_file) {
                perror("fopen sample file");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
    
    // seed RNGs differently on each rank
    unsigned long seed = (unsigned long)time(NULL)
                       ^ ((unsigned long)rank * 0x9e3779b97f4a7c15);
    srand48(seed);      // for drand48()
    srand((unsigned)seed);// for rand()
    
    // load & split data
    float (*all_in)[INPUT_DIM];
    int32_t *all_lb;
    int N_all;
    
    //time loading
    TIC(t_load);    //sets t_load
    //for weak scaling so we can import synthetic data using command line arg
    if (argc < 2) {
         if (rank==0) fprintf(stderr,"Usage: %s data.csv\n",argv[0]);
         MPI_Abort(MPI_COMM_WORLD,1);
       }
       load_csv(argv[1], &all_in, &all_lb, &N_all);
    t_load_elap = TOC(t_load);
    
    if (rank == 0) {
      printf(">> Data load time: %.3f s\n", t_load_elap);
      fflush(stdout);
    }
    
    int N_train = (int)(0.8f * N_all), N_test = N_all - N_train;
    if (!rank) printf("Loaded %d total → %d train / %d test\n",
                      N_all, N_train, N_test);
    
    float (*train_in)[INPUT_DIM] = all_in;
    int32_t *train_lb             = all_lb;
    float (*test_in)[INPUT_DIM]   = all_in + N_train;
    int32_t *test_lb              = all_lb + N_train;
    
    // normalize continuous features using train stats
    static float mean[INPUT_DIM], std[INPUT_DIM];
    for (int j = 0; j < INPUT_DIM; ++j) {
        if (j >= NUM_CONTINUOUS) continue; // skip one hot cats
        mean[j] = std[j] = 0;
        for (int i = 0; i < N_train; ++i) {
            mean[j] += train_in[i][j];
        }
        mean[j] /= N_train;
        for (int i = 0; i < N_train; ++i) {
            float d = train_in[i][j] - mean[j];
            std[j] += d*d;
        }
        std[j] = sqrtf(std[j]/N_train + 1e-6f);
        for (int i = 0; i < N_train; ++i)
            train_in[i][j] = (train_in[i][j] - mean[j]) / std[j];
        for (int i = 0; i < N_test; ++i)
            test_in[i][j]  = (test_in[i][j]  - mean[j]) / std[j];
    }
    
    // initialize model & geometric temperature ladder
    Model model;
    init_model(&model);
    double logT0 = log(T_MIN), logT1 = log(T_MAX);
    double *T = malloc(size * sizeof(double));
    if (!T) MPI_Abort(MPI_COMM_WORLD, 1);
    for (int r = 0; r < size; ++r) {
        double frac = (double)r / (size - 1);
        T[r] = exp(logT0 + frac * (logT1 - logT0));
    }
    
    // static minibatch buffers (minibatch for saving time with gradient computation) for memory aving
    static float xbatch[BATCH_SIZE][INPUT_DIM];
    static int   ybatch[BATCH_SIZE];
    size_t P = forest_param_count();
    float *sendb = malloc(P * sizeof(float));
    float *recvb = malloc(P * sizeof(float));
    if (!sendb || !recvb) MPI_Abort(MPI_COMM_WORLD, 1);
    
    double t_pt_start = MPI_Wtime();
    
    // training + replica exchange loop
    TIC(t_train);
    for (int it = 0; it < MAX_ITERS; ++it) {
        // random minibatch
        int s0 = rand() % (N_train - BATCH_SIZE);
        memcpy(xbatch, train_in + s0, sizeof xbatch);
        memcpy(ybatch, train_lb + s0, sizeof ybatch);
        
        // forward/backward + SGLD
        double start_fwbw = MPI_Wtime();
        double loss = forward_backward_batch(&model, xbatch, ybatch);
        
        float progress = (float)it / MAX_ITERS;
        float eta_t = LEARNING_RATE * powf(1.0f - progress, 0.5f);
        sgld_step(&model, eta_t);
        double t_fwbw = MPI_Wtime() - start_fwbw;
        sum_fwbw += t_fwbw;
        if (t_fwbw > max_fwbw) max_fwbw = t_fwbw;
        //  swap pattern
        // deterministic pairing: even its do (0,1),(2,3),…; odd its do (1,2),(3,4),…
                int phase = it & 1;
                for (int p = phase; p + 1 < size; p += 2) {
                    if (rank == p || rank == p+1) {
                        int partner = (rank == p ? p+1 : p);
                        //time the swap
                        double start_swap = MPI_Wtime();
                        do_swap(rank, partner, it, size,
                                swap_attempts, swap_success,
                                &model, sendb, recvb,
                                P, T,
                                loss);
                        double t_swap = MPI_Wtime() - start_swap;
                        sum_swap += t_swap;
                        if (t_swap > max_swap) max_swap = t_swap;
                    }
                }
        // every SAMPLE_INTERVAL after burn‐in, cold‐chain (rank 0) dumps sample
        if (rank == 0 && it >= BURN_IN && it % SAMPLE_INTERVAL == 0) {
                    forest_serialize_f(&model, sendb);
                    fwrite(sendb, sizeof(float), P, sample_file);
        
                }
        
        // progress printout
        if (!rank && (it % 100) == 0) {
            printf("[iter %5d] loss=%.4f\n", it, loss);
            fflush(stdout);
        }
    }  /* end for(it) */
    t_train_elap = TOC(t_train);
    
    if (rank == 0) {
           fclose(sample_file);
       }
    // save each replica’s final model
    char fname[64];
    snprintf(fname, sizeof(fname), "forest_replica_%02d.bin", rank);
    forest_save(&model, fname);
    
    // cold chain posterior averaging (rank 0)
    float (*probs_accum)[OUTPUT_DIM] = NULL;
    TIC(t_test); //set t_test
    if (rank == 0) {
        const int S = (MAX_ITERS - BURN_IN) / SAMPLE_INTERVAL;
        float *all_samples = malloc(P * S * sizeof(float));
        FILE *sf = fopen(SAMPLE_FILE, "rb");
        fread(all_samples, sizeof(float), P * S, sf);
        fclose(sf);
        
        probs_accum = calloc(N_test, sizeof *probs_accum);
        for (int s = 0; s < S; ++s) {
            forest_deserialize_f(&model, all_samples + s*P);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < N_test; ++i) {
                float prob[OUTPUT_DIM];
                model_predict(&model, test_in[i], prob);
                for (int o = 0; o < OUTPUT_DIM; ++o) {
                    #pragma omp atomic
                    probs_accum[i][o] += prob[o];
                }
            }
        }
        for (int i = 0; i < N_test; ++i)
            for (int o = 0; o < OUTPUT_DIM; ++o)
                probs_accum[i][o] /= S;
        
        free(all_samples);
    }
    t_test_elap = TOC(t_test);
    MPI_Barrier(MPI_COMM_WORLD);
    
    // end load & average
    
    double g_sum_fwbw, g_max_fwbw, g_sum_swap, g_max_swap;
        double g_t_load, g_t_train, g_t_test;
        MPI_Reduce(&sum_fwbw, &g_sum_fwbw, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&max_fwbw, &g_max_fwbw, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&sum_swap, &g_sum_swap, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&max_swap, &g_max_swap, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t_load_elap, &g_t_load, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t_train_elap, &g_t_train, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t_test_elap, &g_t_test, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        double g_sum_ser = 0.0, g_max_ser = 0.0;
        MPI_Reduce(&sum_ser,   &g_sum_ser, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&max_ser,   &g_max_ser, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    // ensemble across all replicas
    float (*local_probs)[OUTPUT_DIM] = calloc(N_test, sizeof *local_probs);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_test; ++i) {
        float prob[OUTPUT_DIM];
        model_predict(&model, test_in[i], prob);
        for (int o = 0; o < OUTPUT_DIM; ++o)
            local_probs[i][o] = prob[o];
    }
    MPI_Allreduce(
        MPI_IN_PLACE,
        local_probs,
        N_test * OUTPUT_DIM,
        MPI_FLOAT,
        MPI_SUM,
        MPI_COMM_WORLD
    );
    for (int i = 0; i < N_test; ++i)
        for (int o = 0; o < OUTPUT_DIM; ++o)
            local_probs[i][o] /= size;
    
    if (rank == 0) {
        int correct = 0;
        for (int i = 0; i < N_test; ++i) {
            int pred = 0;
            for (int o = 1; o < OUTPUT_DIM; ++o)
                if (local_probs[i][o] > local_probs[i][pred])
                    pred = o;
            if (pred == test_lb[i]) ++correct;
        }
        printf("Replica‐ensemble accuracy = %.2f%%\n",
               100.f * correct / N_test);
    }
    free(local_probs);
    //end ensemble across all replicas
    
    // final timing print
    MPI_Barrier(MPI_COMM_WORLD);
    
    MPI_Reduce(swap_attempts, global_attempts, size-1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(swap_success,  global_success,  size-1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    
    // total timing print on rank 0
   
    if (rank == 0) {
            printf("\n-> Timing summary <-\n");
            printf(" Load (max over ranks):%.3f s\n", g_t_load);
            printf(" Train (max over ranks): %.3f s\n", g_t_train);
            printf(" Test  (max over ranks): %.3f s\n", g_t_test);
            printf(" Avg fwbw per iter: %.6f s\n",
                   g_sum_fwbw / (size * (double)MAX_ITERS));
            printf(" Max fwbw single iter: %.6f s\n", g_max_fwbw);
            printf(" Avg swap per iter: %.6f s\n",
                   g_sum_swap / (size * (double)MAX_ITERS));
            printf(" Max swap single attempt: %.6f s\n", g_max_swap);
    
            printf("\nSwap acceptance rates:\n");
            for (int i = 0; i < size-1; ++i) {
                double pct = global_attempts[i]
                    ? 100.0 * global_success[i] / global_attempts[i]
                    : 0.0;
                printf("  chain %2d–%2d: %5.1f%% (%d/%d)\n",
                       i, i+1, pct,
                       global_success[i],
                       global_attempts[i]);
            }
        // print global avg and max serialization times ->
        printf(" Avg serialize per swap:   %.6f s\n",
                       g_sum_ser / (size * (double)MAX_ITERS));
                printf(" Max serialize single swap: %.6f s\n", g_max_ser);
        
            double t_pt_end = MPI_Wtime();
            printf(" Replica‐exchange time = %.3f s\n", t_pt_end - t_pt_start);
        }
    
    free(swap_attempts);
    free(swap_success);
    free(global_attempts);
    free(global_success);
    // cleanup
    free(T);
    free(sendb);
    free(recvb);
    free(all_in);
    free(all_lb);
    if (probs_accum) free(probs_accum);
    
    MPI_Finalize();
    
    return 0;
}

