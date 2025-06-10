#ifndef RNG_H
#define RNG_H

#include <stdint.h>

// A simple thread‐safe RNG interface => safe to call from multiple threads if each has its own RNGState
typedef struct {
    uint64_t state; //RNG keeps its own seed or internal bits, asking RNG for new RN updates this state value and returns something derived form it
} RNGState;

// Initialize an RNG with a given 64-bit seed.
// Returns a newly allocated RNGState => must free!!
RNGState *rng_create(uint64_t seed);

// Free an RNGState
void rng_free(RNGState *rng);

// Return a uniform random in [0,1).
double rng_uniform(RNGState *rng);

// Return a standard Normal(0,1) via Box–Muller: draw u1, u2 from Unif[0,1), then set r = sqrt(-2ln(u1)), \theta = 2\times\pi\times u2, then z1 = rcos(\theta), and can get another independent N(0,1) draw with z2 = rsin(\theta)
double rng_normal(RNGState *rng);

#endif // RNG_H
