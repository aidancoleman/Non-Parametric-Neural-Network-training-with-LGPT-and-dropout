// lg_pt.c

#include "lg_pt.h"
#include "util.h"
#include <string.h>
#include <math.h>

// Helper to compute −U (unscaled log-posterior) on net->theta for a single sample.
// This calls forward_single on each minibatch example and sums cross-entropy,
// plus ARD + weight_decay + dropout prior (if any). Here we assume batch_X, batch_Y are set.
static double unscaled_log_posterior(NetworkState *net) {
    int B = net->batch_size;
    int input_dim = net->input_dim;
    double data_ll = 0.0;

    // For classification with one-hot Y: assume batch_Y[i] is label index 0..K-1
    int out_d = net->layers[net->n_layers - 1].out_dim;
    double *probs = (double *)malloc(sizeof(double) * out_d);

    for (int i = 0; i < B; ++i) {
        double *x = &net->batch_X[i * input_dim];
        int label = (int)net->batch_Y[i];  // 0..out_d-1
        forward_single(net, x);
        // copy output probs
        memcpy(probs, net->activations[net->n_layers], sizeof(double) * out_d);
        data_ll += log(probs[label] + 1e-12);
    }
    free(probs);
    // Average log-likelihood over batch
    data_ll /= (double)B;

    // ARD + weight_decay terms
    double prior_ll = 0.0;
    for (int l = 0; l < net->n_layers; ++l) {
        Layer *L = &net->layers[l];
        int in_d  = L->in_dim;
        int out_d = L->out_dim;
        for (int j = 0; j < out_d; ++j) {
            // weight‐decay: −(weight_decay/2) * sum(w^2)
            int base = j * in_d;
            double sum_w2 = 0.0;
            for (int k = 0; k < in_d; ++k) {
                double w = L->W[base + k];
                sum_w2 += w * w;
            }
            prior_ll -= 0.5 * net->weight_decay * sum_w2;

            // ARD: −(alpha/2) * sum(w^2) + (a−1)ln(alpha) − b*alpha
            double alpha = L->ard[j].alpha;
            double a = L->ard[j].prior_shape;
            double b = L->ard[j].prior_rate;
            prior_ll -= 0.5 * alpha * sum_w2;
            prior_ll += (a - 1.0) * log(alpha + 1e-12) - b * alpha;
        }
    }

    // Dropout‐rate prior (Beta): if learning p.
    double p = net->dropout_p;
    double a = net->dropout_a;
    double b = net->dropout_b;
    if (a > 0.0 && b > 0.0) {
        prior_ll += (a - 1.0) * log(p + 1e-12) + (b - 1.0) * log(1.0 - p + 1e-12);
    }
    return data_ll + prior_ll;
}

// ---------------------- compute_log_posterior ----------------------
double compute_log_posterior(NetworkState *net) {
    double unscaled = unscaled_log_posterior(net);
    return unscaled / net->temperature;
}

// ---------------------- langevin_proposal ----------------------
void langevin_proposal(const NetworkState *net, double *theta_prop, RNGState *rng) {
    int N = net->total_params;
    for (int i = 0; i < N; ++i) {
        double g = net->grad_theta[i];
        double noise = rng_normal(rng);
        theta_prop[i] = net->theta[i] - 0.5 * net->eps_theta * g + sqrt(net->eps_theta) * noise;
    }
    // NOTE: For ARD alphas and p, you could use eps_alpha, eps_p instead; here we use eps_theta for all.
}

// ---------------------- mh_accept_reject ----------------------
int mh_accept_reject(NetworkState *net, const double *theta_prop, double log_post_prop, RNGState *rng) {
    double logu = log(rng_uniform(rng) + 1e-16);
    double log_post_old = net->log_posterior;
    if (logu < (log_post_prop - log_post_old)) {
        // accept
        copy_theta(net, theta_prop, net->theta);
        net->log_posterior = log_post_prop;
        return 1;
    } else {
        // reject
        return 0;
    }
}

// ---------------------- update_ard ----------------------
// Here we do a simple random-walk MH on each alpha_j: alpha' = alpha + Normal(0, eps_alpha).
void update_ard(NetworkState *net, RNGState *rng) {
    int idx = 0;
    for (int l = 0; l < net->n_layers; ++l) {
        Layer *L = &net->layers[l];
        int in_d  = L->in_dim;
        int out_d = L->out_dim;
        // Skip W and b (in flattened theta, W has in_d*out_d entries, then b has out_d).
        idx += in_d * out_d + out_d;
        for (int j = 0; j < out_d; ++j) {
            double old_alpha = L->ard[j].alpha;
            double proposal = old_alpha + net->eps_alpha * rng_normal(rng);
            if (proposal <= 0.0) {
                idx++;  // skip copying alpha in theta
                continue;
            }
            // Temporarily set in network
            L->ard[j].alpha = proposal;
            net->theta[idx] = proposal;
            // Compute new log-posterior on the same mini-batch
            double log_post_prop = compute_log_posterior(net);
            // Restore old alpha for MH check
            L->ard[j].alpha = old_alpha;
            net->theta[idx] = old_alpha;
            double log_post_old = net->log_posterior;
            double logu = log(rng_uniform(rng) + 1e-16);
            if (logu < (log_post_prop - log_post_old)) {
                // accept
                L->ard[j].alpha = proposal;
                net->theta[idx] = proposal;
                net->log_posterior = log_post_prop;
            }
            idx++;
        }
    }
}

// ---------------------- update_dropout_p ----------------------
void update_dropout_p(NetworkState *net, RNGState *rng) {
    double old_p = net->dropout_p;
    double proposal = old_p + net->eps_p * rng_normal(rng);
    if (proposal < 1e-6 || proposal > 1.0 - 1e-6) return;
    net->dropout_p = proposal;
    // Update in theta[]
    int p_idx = net->total_params - 1;
    net->theta[p_idx] = proposal;
    // Compute new log-posterior
    double log_post_prop = compute_log_posterior(net);
    double log_post_old = net->log_posterior;
    double logu = log(rng_uniform(rng) + 1e-16);
    if (logu < (log_post_prop - log_post_old)) {
        // accept
        net->log_posterior = log_post_prop;
    } else {
        // reject
        net->dropout_p = old_p;
        net->theta[p_idx] = old_p;
    }
}

// ---------------------- mpi_replica_exchange ----------------------
void mpi_replica_exchange(NetworkState *net, int rank, int R, MPI_Comm comm) {
    int partner;
    double send_lp = net->log_posterior;
    double recv_lp;
    int tag = 0;

    // We only swap with rank+1 if rank is even, or with rank-1 if rank is odd.
    // This is a simple even–odd scheme.
    if ((rank % 2 == 0) && (rank + 1 < R)) {
        partner = rank + 1;
    } else if ((rank % 2 == 1) && (rank - 1 >= 0)) {
        partner = rank - 1;
    } else {
        return;  // no partner this round
    }

    // First exchange log_posteriors
    MPI_Sendrecv(&send_lp, 1, MPI_DOUBLE, partner, tag,
                 &recv_lp, 1, MPI_DOUBLE, partner, tag,
                 comm, MPI_STATUS_IGNORE);

    // Compute swap acceptance log-ratio
    double T_i   = net->temperature;
    double T_j   = T_i; // placeholder
    MPI_Sendrecv(&T_i, 1, MPI_DOUBLE, partner, tag,
                 &T_j, 1, MPI_DOUBLE, partner, tag,
                 comm, MPI_STATUS_IGNORE);

    // Note: after Sendrecv above, recv_lp is partner’s log_posterior, and T_j is partner’s temperature.

    double log_swap_ratio = (recv_lp / T_i + send_lp / T_j) - (send_lp / T_i + recv_lp / T_j);
    double u = log(rng_uniform((RNGState *)net->rng_state) + 1e-16);
    if (u < log_swap_ratio) {
        // We need to exchange entire theta[] arrays and log_posterior & temperature
        double *theta_buffer = (double *)malloc(sizeof(double) * net->total_params);
        // Exchange theta
        MPI_Sendrecv(net->theta, net->total_params, MPI_DOUBLE, partner, tag,
                     theta_buffer, net->total_params, MPI_DOUBLE, partner, tag,
                     comm, MPI_STATUS_IGNORE);
        // Copy partner’s theta into ours
        memcpy(net->theta, theta_buffer, sizeof(double) * net->total_params);
        free(theta_buffer);

        // Swap log_posterior and temperature
        net->log_posterior = recv_lp;
        net->temperature   = T_j;
    }
}
