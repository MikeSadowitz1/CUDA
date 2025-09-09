#include "neural_network.h"

// Kernel for forward pass of a linear layer
__global__ void linear_forward_kernel(const float* input, const float* weights, const float* bias, float* output, int input_size, int output_size, int batch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * output_size) {
        int row = idx / output_size;
        int col = idx % output_size;
        float sum = 0.0f;
        for (int i = 0; i < input_size; ++i) {
            sum += input[row * input_size + i] * weights[i * output_size + col];
        }
        output[idx] = sum + bias[col];
    }
}

// Kernel for ReLU activation
__global__ void relu_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = fmaxf(0.0f, data[idx]);
    }
}

// Kernel for sigmoid activation
__global__ void sigmoid_kernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] = 1.0f / (1.0f + expf(-data[idx]));
    }
}

// Kernel for backward pass of a linear layer
__global__ void linear_backward_kernel(const float* input, const float* weights, const float* d_output, float* d_input, float* d_weights, float* d_bias, int input_size, int output_size, int batch_size, float learning_rate) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Compute d_input (error propagated to the previous layer)
    if (idx < batch_size * input_size) {
        int row = idx / input_size;
        int col = idx % input_size;
        float sum = 0.0f;
        for (int i = 0; i < output_size; ++i) {
            sum += d_output[row * output_size + i] * weights[col * output_size + i];
        }
        d_input[idx] = sum;
    }

    // Compute d_weights (gradient for the weights)
    // This is a more complex reduction operation. A simplified, but less efficient, version is shown.
    if (idx < input_size * output_size) {
        int w_row = idx / output_size;
        int w_col = idx % output_size;
        float grad = 0.0f;
        for (int i = 0; i < batch_size; ++i) {
            grad += input[i * input_size + w_row] * d_output[i * output_size + w_col];
        }
        d_weights[idx] = grad;
        d_weights[idx] -= learning_rate * d_weights[idx]; // Apply update
    }

    // Compute d_bias (gradient for the bias)
    if (idx < output_size) {
        float grad_bias = 0.0f;
        for (int i = 0; i < batch_size; ++i) {
            grad_bias += d_output[i * output_size + idx];
        }
        d_bias[idx] = grad_bias;
        d_bias[idx] -= learning_rate * d_bias[idx]; // Apply update
    }
}

// Kernel for backward pass of sigmoid activation
__global__ void sigmoid_backward_kernel(const float* output, const float* d_output, float* d_input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        d_input[idx] = d_output[idx] * output[idx] * (1.0f - output[idx]);
    }
}

// Kernel for backward pass of ReLU activation
__global__ void relu_backward_kernel(const float* output, const float* d_output, float* d_input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        d_input[idx] = d_output[idx] * (output[idx] > 0.0f ? 1.0f : 0.0f);
    }
}

// Kernel for the binary cross-entropy loss gradient
__global__ void bce_loss_backward_kernel(const float* y_pred, const float* y_true, float* d_y_pred, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        d_y_pred[idx] = -(y_true[idx] / y_pred[idx]) + ((1.0f - y_true[idx]) / (1.0f - y_pred[idx]));
    }
}

// Main function to orchestrate the neural network training
int main() {
    // --- Model and Data Configuration ---
    const int input_size = 2;
    const int hidden_size = 4;
    const int output_size = 1;
    const int batch_size = 4;
    const int epochs = 1000;
    const float learning_rate = 0.01f;

    // --- Host Data ---
    std::vector<float> h_input(batch_size * input_size);
    std::vector<float> h_true(batch_size * output_size);
    std::vector<float> h_weights1(input_size * hidden_size);
    std::vector<float> h_bias1(hidden_size);
    std::vector<float> h_weights2(hidden_size * output_size);
    std::vector<float> h_bias2(output_size);
    
    // Example dataset (XOR problem)
    h_input = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f};
    h_true = {0.0f, 1.0f, 1.0f, 0.0f};

    // Initialize weights and biases
    // (A more robust initialization strategy is recommended)
    for (size_t i = 0; i < h_weights1.size(); ++i) h_weights1[i] = (rand() % 100) / 100.0f;
    for (size_t i = 0; i < h_bias1.size(); ++i) h_bias1[i] = (rand() % 100) / 100.0f;
    for (size_t i = 0; i < h_weights2.size(); ++i) h_weights2[i] = (rand() % 100) / 100.0f;
    for (size_t i = 0; i < h_bias2.size(); ++i) h_bias2[i] = (rand() % 100) / 100.0f;
    
    // --- Device Memory Allocation ---
    float *d_input, *d_true, *d_output1, *d_output2;
    float *d_weights1, *d_bias1, *d_weights2, *d_bias2;
    float *d_d_output2, *d_d_output1, *d_d_input;
    float *d_d_weights1, *d_d_bias1, *d_d_weights2, *d_d_bias2;
    
    CUDA_CHECK(cudaMalloc(&d_input, batch_size * input_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_true, batch_size * output_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output1, batch_size * hidden_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output2, batch_size * output_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights1, input_size * hidden_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias1, hidden_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights2, hidden_size * output_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias2, output_size * sizeof(float)));
    
    CUDA_CHECK(cudaMalloc(&d_d_output2, batch_size * output_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_output1, batch_size * hidden_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_input, batch_size * input_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_weights1, input_size * hidden_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_bias1, hidden_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_weights2, hidden_size * output_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_d_bias2, output_size * sizeof(float)));

    // --- Copy Data from Host to Device ---
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), batch_size * input_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_true, h_true.data(), batch_size * output_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights1, h_weights1.data(), input_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias1, h_bias1.data(), hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights2, h_weights2.data(), hidden_size * output_size * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias2, h_bias2.data(), output_size * sizeof(float), cudaMemcpyHostToDevice));
    
    // --- CUDA Configuration ---
    const int threads_per_block = 256;
    int blocks1 = (batch_size * hidden_size + threads_per_block - 1) / threads_per_block;
    int blocks2 = (batch_size * output_size + threads_per_block - 1) / threads_per_block;
    
    // --- Training Loop ---
    for (int epoch = 0; epoch < epochs; ++epoch) {
        // --- Forward Pass ---
        linear_forward_kernel<<<blocks1, threads_per_block>>>(d_input, d_weights1, d_bias1, d_output1, input_size, hidden_size, batch_size);
        relu_kernel<<<blocks1, threads_per_block>>>(d_output1, batch_size * hidden_size);
        linear_forward_kernel<<<blocks2, threads_per_block>>>(d_output1, d_weights2, d_bias2, d_output2, hidden_size, output_size, batch_size);
        sigmoid_kernel<<<blocks2, threads_per_block>>>(d_output2, batch_size * output_size);

        // --- Backward Pass (calculate gradients) ---
        bce_loss_backward_kernel<<<blocks2, threads_per_block>>>(d_output2, d_true, d_d_output2, batch_size * output_size);
        sigmoid_backward_kernel<<<blocks2, threads_per_block>>>(d_output2, d_d_output2, d_d_output1, batch_size * output_size);
        linear_backward_kernel<<<blocks2, threads_per_block>>>(d_output1, d_weights2, d_d_output2, d_d_output1, d_d_weights2, d_d_bias2, hidden_size, output_size, batch_size, learning_rate);
        relu_backward_kernel<<<blocks1, threads_per_block>>>(d_output1, d_d_output1, d_d_input, batch_size * hidden_size);
        linear_backward_kernel<<<blocks1, threads_per_block>>>(d_input, d_weights1, d_d_output1, d_d_input, d_d_weights1, d_d_bias1, input_size, hidden_size, batch_size, learning_rate);
    }
    
    // --- Copy final results back to host ---
    std::vector<float> h_output2(batch_size * output_size);
    CUDA_CHECK(cudaMemcpy(h_output2.data(), d_output2, batch_size * output_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // --- Print results ---
    std::cout << "Training complete. Final predictions:" << std::endl;
    for (int i = 0; i < batch_size; ++i) {
        std::cout << "Input: (" << h_input[i*input_size] << ", " << h_input[i*input_size+1] << "), Predicted: " << h_output2[i] << ", True: " << h_true[i] << std::endl;
    }

    // --- Free Device Memory ---
    cudaFree(d_input);
    cudaFree(d_true);
    cudaFree(d_output1);
    cudaFree(d_output2);
    cudaFree(d_weights1);
    cudaFree(d_bias1);
    cudaFree(d_weights2);
    cudaFree(d_bias2);
    cudaFree(d_d_output2);
    cudaFree(d_d_output1);
    cudaFree(d_d_input);
    cudaFree(d_d_weights1);
    cudaFree(d_d_bias1);
    cudaFree(d_d_weights2);
    cudaFree(d_d_bias2);

    return 0;
}
