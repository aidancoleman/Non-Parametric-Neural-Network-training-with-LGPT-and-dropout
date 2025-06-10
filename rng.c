// rng.c

#include "rng.h"
#include <stdlib.h>
#include <math.h>

// Simple xorshift64* illustration, good RNG MCMC and Gaussian noise properties
static uint64_t xorshift64star(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; //shift bits rightward by 12 and then do XOR, if bits match = 0, if they don't = 1
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL; //scramble state and multiply
}

RNGState *rng_create(uint64_t seed) {
    RNGState *r = (RNGState *)malloc(sizeof(RNGState));
    if (!r) return NULL;
    r->state = seed ? seed : 0xCAFEB00CDEAD10CULL; //if user passes seed value then set seed to that otherwise use a default one, hexidecimal following 0x
    return r; //return pointer r to caller holding an initialised RNGState which is now ready to start generating random numbers
}

void rng_free(RNGState *rng) {
    if (rng) free(rng); //if pointer variable rng is non-NULL, free the memory it points to (rng)
}

double rng_uniform(RNGState *rng) {
    uint64_t x = xorshift64star(&rng->state);
    // take top 53 bits to get a double in [0,1) since dividing by 2^53 puts us in this range, and leading 53 bits in 64 digit representation are the mantissa
    return (x >> 11) * (1.0 / 9007199254740992.0);
}

double rng_normal(RNGState *rng) {
    // Box-Muller transform
    double u1 = rng_uniform(rng);
    double u2 = rng_uniform(rng);
    double r = sqrt(-2.0 * log(u1));
    double theta = 2.0 * M_PI * u2;
    return r * cos(theta);
}
