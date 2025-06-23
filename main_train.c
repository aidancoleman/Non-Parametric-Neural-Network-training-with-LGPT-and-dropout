// main_train.c
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <string.h> // for memcpy
#include "nn.h"
#include "forward.h"
#include "rng.h"
#include "util.h"
#include "data.h"
#include "lg_pt.h"

int main(int argc, char **argv) {
    // Initialize MPI
    MPI_Init(&argc, &argv);
    // Enable return errors instead of aborting
    MPI_Errhandler_set(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    int rank, R;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &R);

    // CSV logging header (rank 0 only)
    if (rank == 0) {
        FILE *hf = fopen("train_log.csv", "w");
        if (hf) {
            fprintf(hf, "iter,log_post\n");
            fclose(hf);
        } else {
            perror("fopen train_log.csv");
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // Hyperparameters
    const int n_layers = 3;
    int layer_dims[] = { 4, 50, 30, 3 };
    double dropout_init = 0.2; //on each forward pass, independently drop each hidden neuron with 20% probability
    double weight_decay = 1e-4; //regularization during backprop to subtly shrink weights towards zero to avoid overfitting
    double ard_shape    = 1e-2; //ARD: Automatic Relevance Determination: alpha represents how important each neuron is higher alpha during training means the weight will shrink towards zero, and we assume each alpha has a Gamma prior with shape and rate (inverse shape) hyperparameters. Very small shape => non-informative prior, vague
    double ard_rate     = 1e-2;
    int batch_size      = 32; //how many training examples we process at once when computing a gradient update, more = costly but more accurate. Smaller is lest costly and more noisy which can help us escape local minima
    int N_train         = 150; //number of training samples in dataset
    int input_dim       = 4; //number of features per sample point (so sepal width/length and petal width/length for iris dataset

    // Initialize RNG (unique seed per rank)
    RNGState *rng = rng_create((uint64_t)time(NULL) + rank * 1234567);

    // Initialize network state
    NetworkState *net = network_init(
        n_layers, layer_dims,
        dropout_init, weight_decay,
        ard_shape, ard_rate,
        batch_size
    );
    net->rng_state = rng;

    // Temperature ladder (geometric)
    double tau = 1.2; //spacing factor between adjacent temperatures of replicas so temp ladder = 1.2^0, 1.2^1, 1.2^2, ... <= power taken with pow function on next line
    net->temperature = pow(tau, (double)rank);

    // Load dataset
    double *X, *Y;
    if (load_dataset("features.bin", "labels.bin",
                     N_train, input_dim, &X, &Y) != 0) {
        fprintf(stderr, "[Rank %d] Failed to load dataset.\n", rank);
        MPI_Finalize();
        return -1;
    }

    // LGPT loop parameters
    int total_iters     = 50000;
    int swap_interval   = 1000; //attempt replica exchange every 1000 iterations, balance communication cost overhead with exploration of posterior
    int burn_in         = 10000;
    int sample_interval = 500; //after burn in, every iteration that is a multiple of sample_interval from cold chain's current parameter vector giving us reduced set of posterior samples for inference

    //Start timing
    double t0 = MPI_Wtime();
    //batch_X is the mini batch of input feature vectors,
    //batch_Y is the mini batch of targets (labels for iris data)
    for (int iter = 1; iter <= total_iters; ++iter) {
        // Sample mini-batch
        for (int i = 0; i < batch_size; ++i) {
            int idx = (int)(rng_uniform(rng) * N_train);
            memcpy(
                &net->batch_X[i * input_dim],
                &X[idx * input_dim],
                sizeof(double) * input_dim
            );
            net->batch_Y[i] = Y[idx];
        }

        // Draw dropout masks to decide which weights are dropped
        for (int l = 0; l < n_layers - 1; ++l) {
            draw_dropout_mask(&net->layers[l], net->dropout_p, rng);
        }

        // Compute gradients
        for (int i = 0; i < net->total_params; ++i)
            net->grad_theta[i] = 0.0; //grad_theta is flat array with one slot per weight, bias, ARD-alpha etc ... initialise as all zeros so no leftovers from previous iteration
        for (int i = 0; i < batch_size; ++i) {
            double *x = &net->batch_X[i * input_dim]; //pointer to ith feature vector inside the flattened batch_X array, this single vector can be passed into forward pass routine
            double target[3] = {0.0, 0.0, 0.0}; //create one hot vector for 3-class identification (iris dataset)
            int lbl = (int)net->batch_Y[i];
            if (lbl >= 0 && lbl < layer_dims[n_layers]) // e.g. if lbl = 2 then the one-hot classification vector target becomes [0,0,1]
                target[lbl] = 1.0;
            forward_single(net, x); //forward pass of network on the single input vector x
            backward_single(net, target); //backward pass starting from the output error between network prediction from forward_single and one-hot vector (target), propagate error backwards to compute the derivative of the loss wrt every parameter (weights, biases, ARD alphas) and accumulate in net->grad_theta
        }

        // Langevin proposal
        double *theta_prop = malloc(sizeof(double) * net->total_params);
        langevin_proposal(net, theta_prop, rng); //proposed update, take current net->theta and add a little step in the direction of the gradient and Gaussian noise scaled by the Langevin step-size

        // Compute proposal log-posterior
        double *theta_backup = malloc(sizeof(double) * net->total_params); //in case proposal is rejected
        memcpy(theta_backup, net->theta, sizeof(double) * net->total_params);
        memcpy(net->theta, theta_prop, sizeof(double) * net->total_params); //overwrite net->theta with proposed theta to evaluate how good the proposal is
        double log_post_prop = compute_log_posterior(net); //compute new log posterior of network under proposed parameters
        memcpy(net->theta, theta_backup, sizeof(double) * net->total_params);
        net->log_posterior = compute_log_posterior(net); //log posterior (not normalised) is : proportional to : (the sum of log likelihoods of the data) + (the log of the Gaussian priors on all the weights which includes the weight decay and ARD alphas) + (sum of the log of gamma priors of alphas) + (Beta prior on droput probability)

        // Metropolis–Hastings accept/reject
        mh_accept_reject(net, theta_prop, log_post_prop, rng);
        free(theta_prop);
        free(theta_backup);

        // Update hyperparameters
        update_ard(net, rng);
        update_dropout_p(net, rng);

                // Replica exchange (synchronized)
        if (iter % swap_interval == 0) {
            // Synchronize before swap
            MPI_Barrier(MPI_COMM_WORLD);
            mpi_replica_exchange(net, rank, R, MPI_COMM_WORLD);
            // Synchronize after swap
            MPI_Barrier(MPI_COMM_WORLD);
        }

        // 9) Save cold-chain samples
        if (rank == 0 && iter > burn_in && (iter % sample_interval == 0)) {
            char fname[64];
            snprintf(fname, sizeof(fname), "theta_sample_%d.bin", iter);
            save_theta(net, fname);
        }

        // Log progress
        if (rank == 0 && (iter % 1000 == 0)) {
            printf("[Iter %d] cold-chain log_post = %e\n", iter, net->log_posterior);
            FILE *lf = fopen("train_log.csv", "a");
            if (lf) {
                fprintf(lf, "%d,%.12e\n", iter, net->log_posterior);
                fclose(lf);
            } else {
                perror("fopen train_log.csv");
            }
        }
    }

    // End timing
    double t1 = MPI_Wtime();
    if (rank == 0) {
        double elapsed = t1 - t0;
        printf("TOTAL_TIME %d %f\n", R, elapsed);
        FILE *tf = fopen("scaling_results.csv","a");
        if (tf) {
            fprintf(tf, "%d,%.6f\n", R, elapsed);
            fclose(tf);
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

