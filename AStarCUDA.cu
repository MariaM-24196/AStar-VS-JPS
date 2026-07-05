#include "AStarCUDA.cuh"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/extrema.h>
#include <queue>
#include <unordered_map>
#include <vector>

// CUDA kernel to calculate heuristic
__device__ float calculateHeuristic(int x, int y, int goalX, int goalY) {
    int dx = x - goalX;
    int dy = y - goalY;
    return sqrtf(dx * dx + dy * dy);
}

// CUDA kernel to explore neighbors
__global__ void exploreNeighborsKernel(
    int* d_grid, int width, int height,
    int currentX, int currentY, float currentG,
    int* d_dirX, int* d_dirY, int dirCount,
    int goalX, int goalY,
    bool* d_isValid, float* d_gValues, float* d_hValues,
    int* d_parentX, int* d_parentY) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dirCount) return;

    int dx = d_dirX[idx];
    int dy = d_dirY[idx];
    int newX = currentX + dx;
    int newY = currentY + dy;

    // Check bounds
    if (newX < 0 || newX >= width || newY < 0 || newY >= height) {
        d_isValid[idx] = false;
        return;
    }

    // Check if obstacle
    if (d_grid[newY * width + newX] == 1) {
        d_isValid[idx] = false;
        return;
    }

    // Calculate movement cost
    float moveCost = (dx != 0 && dy != 0) ? 1.414f : 1.0f;
    float tentativeG = currentG + moveCost;

    // Store values
    d_isValid[idx] = true;
    d_gValues[idx] = tentativeG;
    d_hValues[idx] = calculateHeuristic(newX, newY, goalX, goalY);
    d_parentX[idx] = currentX;
    d_parentY[idx] = currentY;
}

std::vector<std::pair<int, int>> AStarCUDA::findPath() {
    // Create grid representation for CUDA
    std::vector<int> h_grid(grid.getHeight() * grid.getWidth());
    for (int y = 0; y < grid.getHeight(); y++) {
        for (int x = 0; x < grid.getWidth(); x++) {
            h_grid[y * grid.getWidth() + x] = grid.isObstacle(x, y) ? 1 : 0;
        }
    }

    // Copy grid to device
    thrust::device_vector<int> d_grid = h_grid;

    // Direction vectors
    std::vector<int> h_dirX = { 0, 1, 1, 1, 0, -1, -1, -1 };
    std::vector<int> h_dirY = { -1, -1, 0, 1, 1, 1, 0, -1 };
    thrust::device_vector<int> d_dirX = h_dirX;
    thrust::device_vector<int> d_dirY = h_dirY;

    // A* algorithm data structures
    std::priority_queue<Node> openSet;
    std::unordered_map<std::pair<int, int>, float> gScore;
    std::unordered_map<std::pair<int, int>, std::pair<int, int>> cameFrom;
    std::unordered_map<std::pair<int, int>, bool> closedSet;

    // Initialize start node
    openSet.push(Node(start.first, start.second, 0.0f, heuristic(start.first, start.second)));
    gScore[start] = 0.0f;

    // Allocate device memory for neighbor exploration
    thrust::device_vector<bool> d_isValid(h_dirX.size());
    thrust::device_vector<float> d_gValues(h_dirX.size());
    thrust::device_vector<float> d_hValues(h_dirX.size());
    thrust::device_vector<int> d_parentX(h_dirX.size());
    thrust::device_vector<int> d_parentY(h_dirX.size());


    while (!openSet.empty()) {
        Node current = openSet.top();
        openSet.pop();

        std::pair<int, int> currentPos = { current.x, current.y };

        // Skip if already processed
        if (closedSet[currentPos]) {
            continue;
        }

        // Mark as processed
        closedSet[currentPos] = true;

        // Check if we reached the goal
        if (current.x == goal.first && current.y == goal.second) {
            return reconstructPath(cameFrom);
        }

        // Launch kernel to explore neighbors
        int threadsPerBlock = 256;
        int blocksPerGrid = (h_dirX.size() + threadsPerBlock - 1) / threadsPerBlock;


        exploreNeighborsKernel << <blocksPerGrid, threadsPerBlock >> > (
            thrust::raw_pointer_cast(d_grid.data()), grid.getWidth(), grid.getHeight(),
            current.x, current.y, gScore[currentPos],
            thrust::raw_pointer_cast(d_dirX.data()), thrust::raw_pointer_cast(d_dirY.data()), h_dirX.size(),
            goal.first, goal.second,
            thrust::raw_pointer_cast(d_isValid.data()),
            thrust::raw_pointer_cast(d_gValues.data()),
            thrust::raw_pointer_cast(d_hValues.data()),
            thrust::raw_pointer_cast(d_parentX.data()),
            thrust::raw_pointer_cast(d_parentY.data()));

        // Synchronize to ensure kernel completion
        cudaDeviceSynchronize();

        // Copy results back to host
        thrust::host_vector<bool> h_isValid = d_isValid;
        thrust::host_vector<float> h_gValues = d_gValues;
        thrust::host_vector<float> h_hValues = d_hValues;
        thrust::host_vector<int> h_parentX = d_parentX;
        thrust::host_vector<int> h_parentY = d_parentY;

        // Process results
        for (int i = 0; i < h_dirX.size(); i++) {
            if (h_isValid[i]) {
                int newX = current.x + h_dirX[i];
                int newY = current.y + h_dirY[i];
                std::pair<int, int> neighborPos = { newX, newY };

                float tentativeG = h_gValues[i];

                // If this path is better than any previous one
                if (gScore.find(neighborPos) == gScore.end() || tentativeG < gScore[neighborPos]) {
                    cameFrom[neighborPos] = currentPos;
                    gScore[neighborPos] = tentativeG;
                    float h = h_hValues[i];
                    openSet.push(Node(newX, newY, tentativeG, h));
                }
            }
        }
    }

    // No path found
    return {};
}