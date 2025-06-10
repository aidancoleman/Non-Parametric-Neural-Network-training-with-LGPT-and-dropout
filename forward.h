// forward.h
#ifndef FORWARD_H
#define FORWARD_H

#include "nn.h"

// Run a forward pass on a single input vector (length = input_dim),
// writing activations into net->activations[…].
void forward_single(NetworkState *net, const double *input);

// Run a backward pass (one example), computing gradients ∇U into net->grad_theta[].
// `target` is a one-hot vector (for classification) or real value (for regression).
void backward_single(NetworkState *net, const double *target);

#endif // FORWARD_H
