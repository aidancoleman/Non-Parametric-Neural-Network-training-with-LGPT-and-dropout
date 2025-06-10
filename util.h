// util.h
/*General helper functions*/
#ifndef UTIL_H
#define UTIL_H

#include <string.h>
#include "nn.h"

// Copy one theta‐array into another (length = net->total_params) so we can save current iteration of parameters before metropolis hastings to see if we want to accept or reject proposal and for swapping a chain's (at one temperature) samples into another during exchange
static inline void copy_theta(const NetworkState *net, const double *src, double *dst) {
    memcpy(dst, src, sizeof(double) * net->total_params);
}

// Compute sum of squared elements of an array of length n.
double sum_squares(const double *arr, int n);

// Index offsets for W, b, alphas, and p in the flattened theta[]
// can adjust these if want to repack differently
void unpack_theta(const NetworkState *net,
                  const double *theta,
                  int layer_dims[],
                  double **W_ptrs[],
                  double **b_ptrs[],
                  double **alpha_ptrs[],
                  double *p_ptr);

// Pack current network fields (W, b, alphas, p) into theta[].
void pack_network(const NetworkState *net);

// Compute dot‐product of two vectors length n.
static inline double dot(const double *a, const double *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

#endif // UTIL_H
