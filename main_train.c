// main_train.c
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "nn.h"
#include "forward.h"
#include "rng.h"
#include "util.h"
#include "data.h"
#include "lg_pt.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, R;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &R);

    // Example hyperparameters (tune these)
    const int n_layers = 3;                       // e.g. two hidden layers + output
    int layer_dims[] = { 4, 50, 30, 3 };       // input=4, hidden1=256, hidden2=128, output=3
    double dropout_init = 0.2;
    double weight_decay = 1e-4;
    double ard_shape    = 1e-2;
    double ard_rate     = 1e-2;
    int batch_size      = 32;
    int N_train         = 150;   // number of historical days
    int input_dim       = 4;

    // Initialize RNG (unique seed per rank)
    RNGState *rng = rng_create((uint64_t)time(NULL) + rank * 1234567);

    // Initialize network state
    NetworkState *net = network_init(n_layers, layer_dims,
                                     dropout_init, weight_decay,
                                     ard_shape, ard_rate,
                                     batch_size);
    net->rng_state = rng;

    // Assign temperature ladder: geometric spacing
    double tau = 1.2;
    net->temperature = pow(tau, (double)rank);

    // Each rank loads full dataset into memory (for simplicity)
    double *X, *Y;
    if (load_dataset("features.bin", "labels.bin", N_train, input_dim, &X, &Y) != 0) {
        fprintf(stderr, "[Rank %d] Failed to load dataset.\n", rank);
        MPI_Finalize();
        return -1;
    }

    // Main LGPT loop
    int total_iters = 50000;
    int swap_interval = 1000;
    int burn_in = 10000;
    int sample_interval = 500;  // how often to save cold-chain theta

    for (int iter = 1; iter <= total_iters; ++iter) {
        // 1) Sample a mini-batch
        for (int i = 0; i < batch_size; ++i) {
            int idx = (int)(rng_uniform(rng) * N_train);
            memcpy(&net->batch_X[i * input_dim], &X[idx * input_dim], sizeof(double) * input_dim);
            net->batch_Y[i] = Y[idx];
        }

        // 2) Draw dropout masks on each hidden layer
        for (int l = 0; l < n_layers - 1; ++l) {
            draw_dropout_mask(&net->layers[l], net->dropout_p, rng);
        }

        // 3) Compute gradient over batch: reset grad_theta, accumulate per sample
        for (int i = 0; i < net->total_params; ++i) {
            net->grad_theta[i] = 0.0;
        }
        for (int i = 0; i < batch_size; ++i) {
            double *x = &net->batch_X[i * input_dim];
            // Build one-hot target vector
            double target[3] = {0.0, 0.0, 0.0};
            int lbl = (int)net->batch_Y[i];
            if (lbl >= 0 && lbl < layer_dims[n_layers]) target[lbl] = 1.0;

            forward_single(net, x);
            backward_single(net, target);

            // Accumulate grad_theta (sum over batch)
            // In backward_single we already wrote net->grad_theta for this single sample,
            // so we can accumulate or average later. For simplicity, assume backward_single
            // already sums over samples (or call it once with batch).
        }
        // Optionally divide grad_theta by batch_size to get average

        // 4) Langevin proposal
        double *theta_prop = (double *)malloc(sizeof(double) * net->total_params);
        langevin_proposal(net, theta_prop, rng);

        // 5) Compute log-posterior of proposal
        // Temporarily copy theta_prop into net, compute, then restore
        double *theta_backup = (double *)malloc(sizeof(double) * net->total_params);
        memcpy(theta_backup, net->theta, sizeof(double) * net->total_params);
        memcpy(net->theta, theta_prop, sizeof(double) * net->total_params);
        net->log_posterior = compute_log_posterior(net);

        double log_post_prop = net->log_posterior;
        // Restore old theta & log_posterior
        memcpy(net->theta, theta_backup, sizeof(double) * net->total_params);
        double log_post_old = compute_log_posterior(net);
        net->log_posterior = log_post_old;

        // 6) MH accept/reject
        mh_accept_reject(net, theta_prop, log_post_prop, rng);

        free(theta_prop);
        free(theta_backup);

        // 7) Update ARD and dropout_p
        update_ard(net, rng);
        update_dropout_p(net, rng);

        // 8) Replica exchange
        if (iter % swap_interval == 0) {
            mpi_replica_exchange(net, rank, R, MPI_COMM_WORLD);
        }

        // 9) Save cold‐chain samples
        if (rank == 0 && iter > burn_in && (iter % sample_interval == 0)) {
            char fname[64];
            snprintf(fname, 64, "theta_sample_%d.bin", iter);
            save_theta(net, fname);
        }

        if (rank == 0 && iter % 1000 == 0) {
            printf("[Iter %d] cold-chain log_post = %e\n", iter, net->log_posterior);
        }
    }

    // Clean up
    free(X);
    free(Y);
    network_free(net);
    rng_free(rng);

    MPI_Finalize();
    return 0;
}
