// network.h
#ifndef NETWORK_H
#define NETWORK_H

#include <stdlib.h>
#include <stdint.h> //portability, allows us to be explicit about how many bits our integers can use

// Maximum dimensions of layers
#define MAX_INPUT_DIM    256    // maximum number of input features
#define MAX_HIDDEN1_DIM 256    // maximum neurons in hidden layer 1
#define MAX_HIDDEN2_DIM 256    // maximum neurons in hidden layer 2
#define MAX_HIDDEN3_DIM 256    // maximum neurons in hidden layer 3
#define MAX_OUTPUT_DIM    3    // e.g. Long, Flat, Short on SNP 500 futures

// ARD hyperparameter for one neuron: controls its incoming‐weight scale, each input is assigned its own scale (precision) hyperparameter to automatically determine the relevance of the input in the network and whether it can be dropped or not (small std dev = drop maybe) first referenced in "MacKay, D. J. C. (1995). “Probable Networks and Plausible Predictions – A Review of Practical Bayesian Methods for Supervised Neural Networks". Let neuron's incoming weights share a Gaussian prior centered at 0 with variance: (\alpha)^{-1} \times Identity matrix. Larger posterior values of \alpha force the weight of that incoming neuron to zero which essentially deactivates it. Alpha is the precision and it is given a prior Gamma(a,b) as is conventional for hyperparameters of Gaussian priors in Bayesian inference that measure dispersion of Gaussian prior variables around their mean due to conjugacy with Gaussian precision.
typedef struct {
    double alpha;         // current precision (scale) for this neuron’s incoming weights
    double prior_shape;   // Gamma(a,b) shape parameter
    double prior_rate;    // Gamma(a,b) rate parameter
} ARDNeuron;

// Represents one fully‐connected layer (weights, biases, ARD, dropout mask)
typedef struct {
    int in_dim;           // number of inputs to this layer
    int out_dim;          // number of outputs (neurons) in this layer

    // We store weights as a flat array of size (out_dim * in_dim)
    // Weight index for neuron j, input k: W[j * in_dim + k]
    double *W;            // weight matrix, length = out_dim * in_dim
    double *b;            // bias vector, length = out_dim

    ARDNeuron *ard;       // array of length = out_dim
    uint8_t *drop_mask;   // length = out_dim (0 = dropped, 1 = active), uint8_t = unsigned 8 bit integer

    // Gradients (same sizes as W and b)
    double *dW;           // gradient w.r.t. W
    double *db;           // gradient w.r.t. b
} Layer;

// Holds the entire neural‐network state for one replica
typedef struct {
    int n_layers;               // total number of layers (including output)
    Layer *layers;              // array of length = n_layers

    // Dropout probability (0 < p < 1)
    // If you want multiple dropout rates, you can store one per layer.
    double dropout_p;

    // Weight‐decay or prior precision hyperparameter (if used separately)
    double weight_decay;        // e.g. 1/σ^2 for Gaussian prior on weights

    // If learning dropout_p, store its Beta(a,b) hyperprior parameters
    double dropout_a;
    double dropout_b;

    // Flattened parameter vector: [all Ws, all bs, all alphas, dropout_p]
    // Length = total_params. Used for MH/Langevin proposals.
    int    total_params;
    double *theta;              // current parameter values
    double *grad_theta;         // gradient accumulator w.r.t. theta

    // Current log-posterior (scaled by 1/temperature)
    double log_posterior;

    // Langevin step sizes for different parameter groups
    double eps_theta;           // step-size for weights/biases
    double eps_alpha;           // step-size for ARD alphas
    double eps_p;               // step-size for dropout_p

    // Temperature for this replica (T ≥ 1)
    double temperature;

    // RNG state pointer (e.g. for xoshiro or PCG)
    void *rng_state;

    // Temporary buffers for forward/backward passes
    // You may allocate these once per replica for mini-batch computations.
    double *activations[MAX_HIDDEN3_DIM + 2];  // pointers for each layer’s activations
    double *pre_activations[MAX_HIDDEN3_DIM + 2]; // linear inputs (z) per layer

    // Mini-batch storage (pointer to batch_size × feature_dim array)
    // Initialize externally or pass in during training calls.
    double *batch_X;            // flattened: batch_size × input_dim
    double *batch_Y;            // length = batch_size
    int      batch_size;
    int      input_dim;
} NetworkState;


// ---------------------- Function Prototypes ----------------------

// Allocate and initialize a NetworkState with specified layer dimensions.
//   layer_dims: array of length (n_layers + 1), where
//       layer_dims[0] = input_dim,
//       layer_dims[1..n_layers-1] = hidden layer sizes,
//       layer_dims[n_layers] = output_dim.
//   dropout_p_init: initial dropout probability (e.g. 0.2).
//   weight_decay: initial weight‐decay (Gaussian prior precision).
//   ard_shape, ard_rate: hyperparameters for ARD Gamma priors.
//   returns: pointer to an allocated NetworkState.
NetworkState *network_init(int n_layers,
                           const int *layer_dims,
                           double dropout_p_init,
                           double weight_decay,
                           double ard_shape,
                           double ard_rate,
                           int batch_size);

// Free all memory keyed by this NetworkState.
void network_free(NetworkState *net);

// Draw a dropout mask for layer ℓ: populate net->layers[ℓ].drop_mask[]
// with 1 (keep) w.p. (1 – dropout_p), 0 (drop) w.p. dropout_p.
void draw_dropout_mask(Layer *layer, double dropout_p, void *rng_state);

// Forward pass for a single example (size = input_dim).
//   Writes per-layer activations into net->activations[ℓ],
//   using net->layers[ℓ].W, .b, and .drop_mask for hidden layers.
//   Returns output in net->activations[n_layers].
void forward_single(NetworkState *net, const double *input);

// Backward pass (single example), computing ∇_θ U(θ) for this sample.
//   target: if classification, a one-hot vector or class index; if regression, a real value.
//   Fills net->grad_theta[] with partials of U = –log p(target | θ) + ARD + weight_decay.
//   You may call this across a mini-batch by summing gradients externally.
void backward_single(NetworkState *net, const double *target);

// Compute the log-posterior (–U) on a given mini-batch + dropout masks.
//   Uses net->batch_X and net->batch_Y arrays (size = batch_size).
//   Returns log p(data | θ) + log p(θ | α) + log p(α) + log p(p).
double compute_log_posterior(NetworkState *net);

// Serialize current theta[] to a binary file (append mode).
void save_theta(NetworkState *net, const char *filename);

// Load a single theta[] from a binary file (e.g. during inference).
void load_theta(NetworkState *net, const char *filename, int sample_index);

#endif // NETWORK_H
