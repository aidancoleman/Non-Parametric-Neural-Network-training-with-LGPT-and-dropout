// util.c

#include "util.h"

#include <string.h>
#include <math.h>

// Sum of squares for ARD gradient, etc.
double sum_squares(const double *arr, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += arr[i] * arr[i];
    }
    return s;
}

// Pack network parameters back into the flat theta[] array.
// Layout must match what network_init used.
void pack_network(const NetworkState *net) {
    int idx = 0;
    for (int l = 0; l < net->n_layers; ++l) {
        Layer *L = &net->layers[l];
        int in_d  = L->in_dim;
        int out_d = L->out_dim;
        // Copy W
        memcpy(&net->theta[idx], L->W, sizeof(double) * in_d * out_d);
        idx += in_d * out_d;
        // Copy b
        memcpy(&net->theta[idx], L->b, sizeof(double) * out_d);
        idx += out_d;
        // Copy alphas
        for (int j = 0; j < out_d; ++j) {
            net->theta[idx++] = L->ard[j].alpha;
        }
    }
    // Copy dropout_p
    net->theta[idx++] = net->dropout_p;
}

// (Optional) unpack_theta if you need it—omitted for now
void unpack_theta(const NetworkState *net,
                  const double *theta,
                  int layer_dims[],
                  double **W_ptrs[],
                  double **b_ptrs[],
                  double **alpha_ptrs[],
                  double *p_ptr)
{
    (void)net; (void)theta;
    (void)layer_dims; (void)W_ptrs;
    (void)b_ptrs; (void)alpha_ptrs; (void)p_ptr;
    // Not used in current code
}
