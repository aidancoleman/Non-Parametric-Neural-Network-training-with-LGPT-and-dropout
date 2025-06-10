// data.c

#include "data.h"
#include <stdio.h>
#include <stdlib.h>

// Assumes features are stored row-major: N consecutive blocks of input_dim doubles.
// Labels are stored as N consecutive doubles.
int load_dataset(const char *features_path,
                 const char *labels_path,
                 int N,
                 int input_dim,
                 double **X,
                 double **Y)
{
    FILE *fX = fopen(features_path, "rb");
    if (!fX) {
        perror("fopen features");
        return -1;
    }
    FILE *fY = fopen(labels_path, "rb");
    if (!fY) {
        perror("fopen labels");
        fclose(fX);
        return -1;
    }

    size_t featsz = (size_t)N * input_dim;
    *X = (double *)malloc(sizeof(double) * featsz);
    if (!*X) {
        perror("malloc X");
        fclose(fX);
        fclose(fY);
        return -1;
    }

    size_t read1 = fread(*X, sizeof(double), featsz, fX);
    if (read1 != featsz) {
        fprintf(stderr, "Expected %zu features but got %zu\n", featsz, read1);
        free(*X);
        fclose(fX);
        fclose(fY);
        return -1;
    }

    *Y = (double *)malloc(sizeof(double) * N);
    if (!*Y) {
        perror("malloc Y");
        free(*X);
        fclose(fX);
        fclose(fY);
        return -1;
    }

    size_t read2 = fread(*Y, sizeof(double), N, fY);
    if (read2 != (size_t)N) {
        fprintf(stderr, "Expected %d labels but got %zu\n", N, read2);
        free(*X);
        free(*Y);
        fclose(fX);
        fclose(fY);
        return -1;
    }

    fclose(fX);
    fclose(fY);
    return 0;
}
