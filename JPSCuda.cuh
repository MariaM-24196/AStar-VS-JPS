#pragma once
#include "PathFinder.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

class JPSCuda : public PathFinder {
public:
    JPSCuda(const Grid& g, std::pair<int, int> s, std::pair<int, int> e)
        : PathFinder(g, s, e) {
    }

    std::vector<std::pair<int, int>> findPath() override;
};

// CUDA kernel declarations
__global__ void findJumpPointsKernel(
    int* d_grid, int width, int height,
    int currentX, int currentY,
    int* d_dirX, int* d_dirY, int dirCount,
    int goalX, int goalY,
    bool* d_foundJumpPoint, int* d_jumpX, int* d_jumpY,
    bool* d_visited, int maxIterations);

__device__ bool hasForced(int* grid, int width, int height, int x, int y, int dx, int dy);
__device__ float calculateHeuristicJPS(int x, int y, int goalX, int goalY);
