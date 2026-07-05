#pragma once
#include "PathFinder.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

class AStarCUDA : public PathFinder {
public:
    AStarCUDA(const Grid& g, std::pair<int, int> s, std::pair<int, int> e)
        : PathFinder(g, s, e) {
    }

    std::vector<std::pair<int, int>> findPath() override;
};

// CUDA kernel declarations
__global__ void exploreNeighborsKernel(
    int* d_grid, int width, int height,
    int currentX, int currentY, float currentG,
    int* d_dirX, int* d_dirY, int dirCount,
    int goalX, int goalY,
    bool* d_isValid, float* d_gValues, float* d_hValues,
    int* d_parentX, int* d_parentY);

__device__ float calculateHeuristic(int x, int y, int goalX, int goalY);