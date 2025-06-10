// forward.c

#include "nn.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

// ---------------------- Activation Helpers ----------------------

// ReLU activation: max(0, x)
static inline double relu(double x) {
    return (x > 0.0) ? x : 0.0;
}

// Derivative of ReLU: 1 if x > 0, else 0
static inline double relu_derivative(double x) {
    return (x > 0.0) ? 1.0 : 0.0;
}

// Apply softmax to a vector of length `len` in-place.
// Assumes net->pre_activations[last] holds the logits.
static void softmax(double *logits, int len) {
    double max_logit = logits[0];
    for (int i = 1; i < len; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < len; ++i) {
        logits[i] = exp(logits[i] - max_logit);
        sum_exp += logits[i];
    }
    for (int i = 0; i < len; ++i) {
        logits[i] /= sum_exp;
    }
}

// ---------------------- forward_single ----------------------
void forward_single(NetworkState *net, const double *input) {
    // Layer 0: copy input into activations[0]
    int in_dim = net->layers[0].in_dim;
    memcpy(net->activations[0], input, sizeof(double) * in_dim);

    // For each layer l = 0 .. n_layers-2 (hidden layers)
    for (int l = 0; l < net->n_layers - 1; ++l) {
        Layer *L = &net->layers[l];
        double *prev_act = net->activations[l];
        double *pre_act  = net->pre_activations[l + 1];
        double *act      = net->activations[l + 1];

        int in_d  = L->in_dim;
        int out_d = L->out_dim;

        // Compute pre-activations: pre_act[j] = sum_k W[j*in_d + k] * prev_act[k] + b[j]
        for (int j = 0; j < out_d; ++j) {
            double sum = L->b[j];
            int base = j * in_d;
            for (int k = 0; k < in_d; ++k) {
                sum += L->W[base + k] * prev_act[k];
            }
            pre_act[j] = sum;
        }

        // Apply ReLU and dropout mask
        for (int j = 0; j < out_d; ++j) {
            double r = relu(pre_act[j]);
            act[j] = (L->drop_mask[j] ? r : 0.0);
        }
    }

    // Output layer: l = n_layers-1
    int out_layer = net->n_layers - 1;
    Layer *Lout = &net->layers[out_layer];
    double *prev_act = net->activations[out_layer];
    double *pre_act  = net->pre_activations[out_layer + 1];
    double *act      = net->activations[out_layer + 1];

    int in_d  = Lout->in_dim;
    int out_d = Lout->out_dim;

    // Compute logits
    for (int j = 0; j < out_d; ++j) {
        double sum = Lout->b[j];
        int base = j * in_d;
        for (int k = 0; k < in_d; ++k) {
            sum += Lout->W[base + k] * prev_act[k];
        }
        pre_act[j] = sum;
    }

    // Apply softmax into act[]
    softmax(pre_act, out_d);
    for (int j = 0; j < out_d; ++j) {
        act[j] = pre_act[j];
    }
}

// ---------------------- backward_single ----------------------
void backward_single(NetworkState *net, const double *target) {
    // Zero out all gradients in theta
    for (int i = 0; i < net->total_params; ++i) {
        net->grad_theta[i] = 0.0;
    }

    // Temporary storage for deltas per layer
    double *deltas[MAX_HIDDEN3_DIM + 2] = {0};
    for (int l = 0; l <= net->n_layers; ++l) {
        int dim = (l == 0) ? net->layers[0].in_dim :
                  net->layers[l - 1].out_dim;
        deltas[l] = (double *)malloc(sizeof(double) * dim);
    }

    // 1. Compute delta at output layer
    int Lout_idx = net->n_layers - 1;
    Layer *Lout = &net->layers[Lout_idx];
    double *act_out = net->activations[net->n_layers];
    double *delta_out = deltas[net->n_layers];

    int out_d = Lout->out_dim;
    // For classification: cross-entropy loss with one-hot target
    for (int j = 0; j < out_d; ++j) {
        delta_out[j] = act_out[j] - target[j];  // softmax derivative
    }

    // 2. Backprop through layers l = n_layers-1 down to l = 0
    for (int l = net->n_layers - 1; l >= 0; --l) {
        Layer *L = &net->layers[l];
        double *prev_act = net->activations[l];
        double *delta_curr = deltas[l + 1];

        int in_d  = L->in_dim;
        int out_d = L->out_dim;

        // Compute gradients w.r.t. W and b for this layer
        // Also accumulate delta for previous layer (l) if l > 0
        double *delta_prev = (l > 0) ? deltas[l] : NULL;

        // Initialize delta_prev to zero if exists
        if (delta_prev) {
            for (int i = 0; i < in_d; ++i) {
                delta_prev[i] = 0.0;
            }
        }

        // Weight and bias gradients
        for (int j = 0; j < out_d; ++j) {
            // Gradient w.r.t. bias
            L->db[j] = delta_curr[j];

            int base = j * in_d;
            for (int k = 0; k < in_d; ++k) {
                // Gradient w.r.t. W[j,k] = delta_curr[j] * prev_act[k]
                L->dW[base + k] = delta_curr[j] * prev_act[k];

                // Propagate to delta_prev if not input layer
                if (delta_prev) {
                    delta_prev[k] += L->W[base + k] * delta_curr[j];
                }
            }
        }

        // If not input layer, apply activation derivative and dropout mask
        if (l > 0) {
            Layer *Lprev = &net->layers[l - 1];
            for (int i = 0; i < in_d; ++i) {
                double da = relu_derivative(net->pre_activations[l][i]);
                delta_prev[i] *= da;
                // Apply dropout mask: if neuron was dropped, gradient is zero
                delta_prev[i] *= Lprev->drop_mask[i];
            }
        }
    }

    // 3. Flatten gradients into net->grad_theta[], including ARD & weight_decay

    int idx = 0;
    for (int l = 0; l < net->n_layers; ++l) {
        Layer *L = &net->layers[l];
        int in_d  = L->in_dim;
        int out_d = L->out_dim;

        // a) Weight gradients
        for (int j = 0; j < out_d; ++j) {
            int base = j * in_d;
            for (int k = 0; k < in_d; ++k) {
                // dU/dW = dW (from backprop) + weight_decay * W
                double grad = L->dW[base + k] + net->weight_decay * L->W[base + k];
                net->grad_theta[idx++] = grad;
            }
        }

        // b) Bias gradients
        for (int j = 0; j < out_d; ++j) {
            net->grad_theta[idx++] = L->db[j];
        }

        // c) ARD alpha gradients
        for (int j = 0; j < out_d; ++j) {
            // For neuron j, sum of squared weights
            double sum_w2 = 0.0;
            int base = j * in_d;
            for (int k = 0; k < in_d; ++k) {
                double w = L->W[base + k];
                sum_w2 += w * w;
            }
            // derivative of U w.r.t alpha_j: 0.5 * sum_w2 - (a-1)/alpha_j + b
            ARDNeuron *n = &L->ard[j];
            double a = n->prior_shape;
            double b = n->prior_rate;
            double alpha = n->alpha;
            double grad_alpha = 0.5 * sum_w2 - (a - 1.0) / alpha + b;
            net->grad_theta[idx++] = grad_alpha;
        }
    }

    // d) Dropout rate p gradient (if learning p)
    {
        // We did not accumulate gradient for p in this single sample version.
        // Placeholder: set gradient to zero; actual implementation may require summing 
        // over loss w.r.t. p across batch.
        net->grad_theta[idx++] = 0.0;
    }

    // Free delta buffers
    for (int l = 0; l <= net->n_layers; ++l) {
        free(deltas[l]);
    }
}
