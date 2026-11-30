#pragma once
/**
 * @file cuda_check.h
 * @brief Internal CUDA error checking. Throws instead of terminating the
 *        process, so callers can recover from e.g. out-of-memory.
 */

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t cuda_check_err_ = (call);                                \
        if (cuda_check_err_ != cudaSuccess) {                                \
            throw std::runtime_error(                                        \
                std::string("CUDA error at ") + __FILE__ + ":" +             \
                std::to_string(__LINE__) + ": " +                            \
                cudaGetErrorString(cuda_check_err_));                        \
        }                                                                    \
    } while (0)
