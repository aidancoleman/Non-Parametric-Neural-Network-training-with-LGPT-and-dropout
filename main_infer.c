// main_infer.c

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "nn.h"
#include "forward.h"
#include "rng.h"

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <theta_samples_dir> <today_features.bin> <output_signals.txt>\n", argv[0]);
        return -1;
    }

    const char *theta_dir = argv[1]; //path to directory containing saved posterior samples
    const char *feat_path = argv[2]; //file name for feature vector
    const char *out_path  = argv[3]; //where program outputs signals (buy and sell in trading scenario, iris identification)

    // Hyperparams (must match training):
    const int n_layers = 3;
    int layer_dims[] = { 64, 256, 128, 3 };
    double dropout_init = 0.2;   // will be overwritten by each theta file
    double weight_decay = 1e-4; //larger weight decay => I really want my weights to stay small
    double ard_shape    = 1e-2; //gamma prior hyperparameters regarding automatic relevance determination weights alpha on the weights larger => turn off weight
    double ard_rate     = 1e-2;
    int batch_size      = 1;     // single example at a time
    int input_dim       = layer_dims[0];

    // Load today’s features: assume exactly input_dim doubles per file
    FILE *f = fopen(feat_path, "rb");
    if (!f) {
        perror("fopen today_features");
        return -1;
    }
    double *x_today = (double *)malloc(sizeof(double) * input_dim);
    fread(x_today, sizeof(double), input_dim, f);
    fclose(f);

    // Discover how many theta samples exist in theta_dir
    // (For simplicity, assume samples are named theta_sample_<iter>.bin)
    // In a real implementation, would scan the directory with opendir()/readdir().

    const int S = 50;  // number of posterior samples
    const int T = 20;  // number of MC dropout passes per sample

    char sample_files[S][64];
    for (int s = 0; s < S; ++s) {
        // Example: files named theta_sample_10000.bin, 10500.bin, etc.
        snprintf(sample_files[s], 64, "%s/theta_sample_%d.bin", theta_dir, 10000 + s * 500);
    }

    // Storage for each sample’s mean/std
    double sample_means[S];
    double sample_vars[S];

    #pragma omp parallel for
    for (int s = 0; s < S; ++s) {
        // Initialize a fresh network and RNG
        NetworkState *net = network_init(n_layers, layer_dims, dropout_init,
                                         weight_decay, ard_shape, ard_rate, batch_size);
        RNGState *rng = rng_create((uint64_t)time(NULL) + s * 12345); //s is the replica index and each run starts with different random stream
        net->rng_state = rng; //Saves same RNG pointer inside NetworkState struct so that all parts of network (forward passes, dropout masks, Langevin noise, etc.) can draw from the same random‐number generator instance

        // Load the s-th theta sample into net->theta[]
        load_theta(net, sample_files[s], 0);

        // Arrays to store the T outputs
        double outputs[T];
        for (int t = 0; t < T; ++t) {
            // Draw new dropout masks
            for (int l = 0; l < n_layers - 1; ++l) {
                draw_dropout_mask(&net->layers[l], net->dropout_p, rng);
            }
            forward_single(net, x_today); //single forward pass: first layer: z^(1) = W^(1)x_today + b^(1), i.e. apply activation function and dropout mask and add bias to inputs, store results in net->activations[1], propagate activations forward, then compute pre-softmax outputs at final layer z^(L) and we can optionally apply softmax to get class probabilities in net->activations[L}
            double *probs = net->activations[n_layers];
            // Convert to a single expected return: (prob_long − prob_short)
            outputs[t] = probs[0] - probs[2];
        }
        // Compute mean and variance of outputs[]
        double sum = 0.0;
        for (int t = 0; t < T; ++t) sum += outputs[t];
        double mean = sum / T;
        double var_sum = 0.0;
        for (int t = 0; t < T; ++t) {
            double d = outputs[t] - mean;
            var_sum += d * d;
        }
        double variance = var_sum / (T - 1);

        sample_means[s] = mean;
        sample_vars[s]  = variance;

        // Cleanup
        network_free(net);
        rng_free(rng);
    }

    // Aggregate over S samples
    double overall_mean = 0.0;
    for (int s = 0; s < S; ++s) overall_mean += sample_means[s];
    overall_mean /= S;

    double overall_var_sum = 0.0;
    for (int s = 0; s < S; ++s) {
        double d = sample_means[s] - overall_mean;
        overall_var_sum += d * d + sample_vars[s];
    }
    // Use Var(X) = E[Var(X|theta)] + Var(E[X|theta])
    double overall_variance = overall_var_sum / S;

    // Write trade signal based on mean ± std
    FILE *fo = fopen(out_path, "w");
    if (!fo) {
        perror("fopen output_signals");
        free(x_today);
        return -1;
    }
    double stddev = sqrt(overall_variance);
    if (overall_mean > 0.005 && stddev < 0.01) {
        fprintf(fo, "BUY 1\n");
    } else if (overall_mean < -0.005 && stddev < 0.01) {
        fprintf(fo, "SELL 1\n");
    } else {
        fprintf(fo, "FLAT\n");
    }
    fclose(fo);

    free(x_today);
    return 0;
}
