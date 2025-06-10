// io.c
#include "nn.h"
#include <stdio.h>

void load_theta(NetworkState *net,
                const char *filename,
                int sample_index)
{
    FILE *f = fopen(filename, "rb");
    if (!f) {
        perror("fopen load_theta");
        return;
    }

    // if you stored multiple samples in one file back-to-back:
    if (sample_index > 0) {
        size_t offset = (size_t)sample_index * net->total_params * sizeof(double);
        if (fseek(f, offset, SEEK_SET) != 0) {
            perror("fseek load_theta");
            fclose(f);
            return;
        }
    }

    size_t got = fread(net->theta, sizeof(double), net->total_params, f);
    if (got != (size_t)net->total_params) {
        fprintf(stderr,
                "load_theta: expected %d doubles but got %zu\n",
                net->total_params, got);
    }
    fclose(f);
}

void save_theta(NetworkState *net, const char *filename) {
    FILE *f = fopen(filename, "wb");
    if (!f) {
        perror("fopen save_theta");
        return;
    }
    size_t written = fwrite(net->theta, sizeof(double), net->total_params, f);
    if (written != (size_t)net->total_params) {
        fprintf(stderr, "save_theta: wrote %zu of %d params\n",
                written, net->total_params);
    }
    fclose(f);
}
