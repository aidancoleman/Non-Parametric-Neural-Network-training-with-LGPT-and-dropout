// lg_pt.h
#ifndef LG_PT_H
#define LG_PT_H

#include "nn.h"
#include "rng.h"
#include <mpi.h>

// Perform one Langevin‐gradient proposal for net->theta → theta_prop.
// Uses net->grad_theta[], net->eps_theta, and rng for noise.
// The proposed parameters go into theta_prop (length = net->total_params).
void langevin_proposal(const NetworkState *net, double *theta_prop, RNGState *rng);

// Compute log-posterior (–U) on current net->theta (uses batch_X/batch_Y).
// Returns log p(data | θ) + log p(θ | α) + log p(α) + log p(p), /net->temperature.
double compute_log_posterior(NetworkState *net);

// Given net->theta_prop[] and its log_post_prop,
// do a Metropolis–Hastings accept/reject (in-place).
// Returns 1 if accepted, 0 if rejected.
int mh_accept_reject(NetworkState *net, const double *theta_prop, double log_post_prop, RNGState *rng);

// Update ARD hyperparameters (net->layers[ℓ].ard[j].alpha) via one small MH or Langevin step.
void update_ard(NetworkState *net, RNGState *rng);

// Update dropout rate p via MH step (proposal ∼ Normal(p, eps_p), truncated to [0,1]).
void update_dropout_p(NetworkState *net, RNGState *rng);

// Attempt adjacent‐replica swaps across MPI ranks.
//   `net` is this rank’s state, `rank` is MPI rank, `R` is total ranks.
//   Uses MPI_COMM_WORLD.  Returns nothing, but may swap net->theta and net->log_posterior.
void mpi_replica_exchange(NetworkState *net, int rank, int R, MPI_Comm comm);

#endif // LG_PT_H
