#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <iostream>
#include <vector>

// CUDA Error Checking macro for simpler error handling
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// CUDA kernel for the forward pass of a linear layer
__global__ void linear_forward_kernel(const float* input, const float* weights, const float* bias, float* output, int input_size, int output_size, int batch_size);

// CUDA kernel for the ReLU activation function
__global__ void relu_kernel(float* data, int size);

// CUDA kernel for the sigmoid activation function
__global__ void sigmoid_kernel(float* data, int size);

// CUDA kernel for the backward pass of a linear layer (gradient update)
__global__ void linear_backward_kernel(const float* input, const float* weights, const float* d_output, float* d_input, float* d_weights, float* d_bias, int input_size, int output_size, int batch_size, float learning_rate);

// CUDA kernel for the backward pass of the sigmoid activation
__global__ void sigmoid_backward_kernel(const float* output, const float* d_output, float* d_input, int size);

// CUDA kernel for the backward pass of the ReLU activation
__global__ void relu_backward_kernel(const float* output, const float* d_output, float* d_input, int size);

// CUDA kernel for the binary cross-entropy loss gradient
__global__ void bce_loss_backward_kernel(const float* y_pred, const float* y_true, float* d_y_pred, int size);

#endif // NEURAL_NETWORK_H
