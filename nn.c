// nn.c

#include "nn.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

// Placeholder RNG functions.
//static makes this private to the file that defines it, can't be exported to the final object file
static double uniform_rand(void *rng_state) {
    (void)rng_state;  // suppress unused warning
    return (double)rand() / (double)RAND_MAX;
}

// ---------------------- network_init ----------------------
NetworkState *network_init(int n_layers,
                           const int *layer_dims,
                           double dropout_p_init,
                           double weight_decay /* precision of the Gaussian prior on the weights add this penalty term later when we compute the log-posterior (or loss) for each weight w*/,
                           double ard_shape,
                           double ard_rate,
                           int batch_size)
{
    if (n_layers < 1) {
        fprintf(stderr, "Error: network_init requires at least 1 layer.\n");
        return NULL;
    }

    NetworkState *net = (NetworkState *)malloc(sizeof(NetworkState));
    if (!net) {
        perror("malloc NetworkState");
        return NULL;
    }

    net->n_layers = n_layers;
    net->dropout_p = dropout_p_init;
    net->weight_decay = weight_decay;
    net->dropout_a = ard_shape;   // Reusing ARD shape/rate for dropout prior if desired
    net->dropout_b = ard_rate;

    // Allocate Layer array
    net->layers = (Layer *)calloc(n_layers, sizeof(Layer));
    if (!net->layers) {
        perror("calloc layers");
        free(net);
        return NULL;
    }

    // Initialize each layer
    int total_params = 0;
    for (int l = 0; l < n_layers; ++l) {
        int in_dim  = layer_dims[l];
        int out_dim = layer_dims[l + 1];
        Layer *L = &net->layers[l];

        L->in_dim  = in_dim;
        L->out_dim = out_dim;

        // Allocate weight matrix and bias vector
        L->W = (double *)malloc(sizeof(double) * in_dim * out_dim);
        L->b = (double *)malloc(sizeof(double) * out_dim);
        L->dW = (double *)malloc(sizeof(double) * in_dim * out_dim);
        L->db = (double *)malloc(sizeof(double) * out_dim);
        L->ard = (ARDNeuron *)malloc(sizeof(ARDNeuron) * out_dim);
        L->drop_mask = (uint8_t *)malloc(sizeof(uint8_t) * out_dim);

        if (!L->W || !L->b || !L->dW || !L->db || !L->ard || !L->drop_mask) {
            fprintf(stderr, "Error: memory allocation failed in network_init layer %d\n", l);
            // Free previously allocated layers
            for (int k = 0; k <= l; ++k) {
                free(net->layers[k].W);
                free(net->layers[k].b);
                free(net->layers[k].dW);
                free(net->layers[k].db);
                free(net->layers[k].ard);
                free(net->layers[k].drop_mask);
            }
            free(net->layers);
            free(net);
            return NULL;
        }

        // Initialize weights & biases (e.g., small random values)
        for (int i = 0; i < in_dim * out_dim; ++i) {
            L->W[i] = ((double)rand() / RAND_MAX - 0.5) * 0.1; // uniform [-0.05, 0.05]
            L->dW[i] = 0.0;
        }
        for (int j = 0; j < out_dim; ++j) {
            L->b[j] = 0.0;
            L->db[j] = 0.0;
            L->drop_mask[j] = 1; 
            // Initialize ARD neurons
            L->ard[j].alpha = ard_rate;        // start at prior rate/shape mode
            L->ard[j].prior_shape = ard_shape;
            L->ard[j].prior_rate  = ard_rate;
        }

        // Count parameters: W + b + alpha
        total_params += (in_dim * out_dim) + out_dim;   // weights + biases
        total_params += out_dim;                        // alphas
    }

    // Add one parameter for dropout_p if learning it
    total_params += 1;

    net->total_params = total_params;

    // Allocate theta and grad_theta
    net->theta = (double *)malloc(sizeof(double) * total_params);
    net->grad_theta = (double *)calloc(total_params, sizeof(double));
    if (!net->theta || !net->grad_theta) {
        perror("malloc theta/grad_theta");
        network_free(net);
        return NULL;
    }

    // Initialize theta by flattening W, b, alphas, dropout_p
    int idx = 0;
    for (int l = 0; l < n_layers; ++l) {
        Layer *L = &net->layers[l];
        int in_dim  = L->in_dim;
        int out_dim = L->out_dim;
        // Copy W
        for (int i = 0; i < in_dim * out_dim; ++i) {
            net->theta[idx++] = L->W[i];
        }
        // Copy b
        for (int j = 0; j < out_dim; ++j) {
            net->theta[idx++] = L->b[j];
        }
        // Copy alphas
        for (int j = 0; j < out_dim; ++j) {
            net->theta[idx++] = L->ard[j].alpha;
        }
    }
    // Copy initial dropout_p
    net->theta[idx++] = net->dropout_p;

    // Set default log-posterior to a large negative
    net->log_posterior = -1e300;

    // Initialize Langevin step sizes to small defaults
    net->eps_theta = 1e-4;
    net->eps_alpha = 1e-6;
    net->eps_p     = 1e-6;

    // Temperature will be set externally (by replica index)
    net->temperature = 1.0;

    // Initialize RNG state (placeholder, user should set externally)
    net->rng_state = NULL;

    // Allocate activation buffers per layer
    net->input_dim = layer_dims[0];
    net->batch_size = batch_size;
    for (int l = 0; l <= n_layers; ++l) {
        int dim = layer_dims[l];
        net->activations[l]     = (double *)malloc(sizeof(double) * dim);
        net->pre_activations[l] = (double *)malloc(sizeof(double) * dim);
        if (!net->activations[l] || !net->pre_activations[l]) {
            fprintf(stderr, "Error: cannot allocate activations for layer %d\n", l);
            network_free(net);
            return NULL;
        }
    }

    // Allocate mini-batch storage
    net->batch_X = (double *)malloc(sizeof(double) * batch_size * layer_dims[0]);
    net->batch_Y = (double *)malloc(sizeof(double) * batch_size);
    if (!net->batch_X || !net->batch_Y) {
        perror("malloc batch_X/batch_Y");
        network_free(net);
        return NULL;
    }

    return net;
}

// ---------------------- network_free ----------------------
void network_free(NetworkState *net)
{
    if (!net) return;

    // Free layers
    for (int l = 0; l < net->n_layers; ++l) {
        Layer *L = &net->layers[l];
        free(L->W);
        free(L->b);
        free(L->dW);
        free(L->db);
        free(L->ard);
        free(L->drop_mask);
    }
    free(net->layers);

    // Free theta arrays
    free(net->theta);
    free(net->grad_theta);

    // Free activations
    for (int l = 0; l <= net->n_layers; ++l) {
        free(net->activations[l]);
        free(net->pre_activations[l]);
    }

    // Free mini-batch buffers
    free(net->batch_X);
    free(net->batch_Y);

    // Finally free the struct itself
    free(net);
}

// ---------------------- draw_dropout_mask ----------------------
void draw_dropout_mask(Layer *layer, double dropout_p, void *rng_state)
{
    if (!layer || !layer->drop_mask) return;
    for (int j = 0; j < layer->out_dim; ++j) {
        double u = uniform_rand(rng_state);
        if (u < dropout_p) {
            layer->drop_mask[j] = 0;
        } else {
            layer->drop_mask[j] = 1;
        }
    }
}
