// data.h
#ifndef DATA_H
#define DATA_H

#include <stddef.h>

// Simple interface to load feature/label arrays from binary files.
// Each file contains raw doubles; features: [N × input_dim], labels: [N].

// Loads `N` samples of dimension `input_dim` from `features_path`
// into an allocated array *X (length = N * input_dim).
// Loads `N` scalar labels from `labels_path` into *Y (length = N).
// Returns 0 on success, nonzero on failure.
int load_dataset(const char *features_path,
                 const char *labels_path,
                 int N,
                 int input_dim,
                 double **X,
                 double **Y);

#endif // DATA_H
