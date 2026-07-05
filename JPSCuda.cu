#include "JPSCuda.cuh"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <queue>
#include <unordered_map>
#include <vector>
#include <cmath>

// Define hash function for std::pair to use in unordered_map

// Define directions (8-connected grid)
const std::vector<std::pair<int, int>> directions = {
    {0, -1}, {1, -1}, {1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}
};

// Device function to calculate heuristic (Euclidean distance)
__device__ float calculateHeuristicJPS(int x, int y, int goalX, int goalY) {
    int dx = x - goalX;
    int dy = y - goalY;
    return sqrtf(dx * dx + dy * dy);
}

// Device function to check if a position is within grid bounds
__device__ bool isInBounds(int x, int y, int width, int height) {
    return x >= 0 && x < width && y >= 0 && y < height;
}

// Device function to check if a cell is free (not an obstacle)
__device__ bool isFree(int* grid, int width, int height, int x, int y) {
    if (!isInBounds(x, y, width, height)) return false;
    return grid[y * width + x] == 0;
}

// Device function to check if a cell is an obstacle
__device__ bool isObstacle(int* grid, int width, int height, int x, int y) {
    if (!isInBounds(x, y, width, height)) return true; // Consider out-of-bounds as obstacles
    return grid[y * width + x] == 1;
}

// Improved device function to check forced neighbors
__device__ bool hasForced(int* grid, int width, int height, int x, int y, int dx, int dy) {
    // Bounds check
    if (!isInBounds(x, y, width, height) || isObstacle(grid, width, height, x, y)) {
        return false;
    }

    // Diagonal direction
    if (dx != 0 && dy != 0) {
        // Check for forced neighbors in diagonal movement
        bool obstacle1 = isObstacle(grid, width, height, x - dx, y);
        bool obstacle2 = isObstacle(grid, width, height, x, y - dy);

        // Only check for free cells if there's an obstacle
        if (obstacle1 && isFree(grid, width, height, x - dx, y + dy)) return true;
        if (obstacle2 && isFree(grid, width, height, x + dx, y - dy)) return true;

        return false;
    }
    // Horizontal direction
    else if (dx != 0) {
        // Check for forced neighbors in horizontal movement
        if (isObstacle(grid, width, height, x, y + 1) && isFree(grid, width, height, x + dx, y + 1)) return true;
        if (isObstacle(grid, width, height, x, y - 1) && isFree(grid, width, height, x + dx, y - 1)) return true;

        return false;
    }
    // Vertical direction
    else if (dy != 0) {
        // Check for forced neighbors in vertical movement
        if (isObstacle(grid, width, height, x + 1, y) && isFree(grid, width, height, x + 1, y + dy)) return true;
        if (isObstacle(grid, width, height, x - 1, y) && isFree(grid, width, height, x - 1, y + dy)) return true;

        return false;
    }

    return false;
}

// Kernel to find jump points
__global__ void findJumpPointsKernel(
    int* d_grid, int width, int height,
    int currentX, int currentY,
    int* d_dirX, int* d_dirY, int dirCount,
    int goalX, int goalY,
    bool* d_foundJumpPoint, int* d_jumpX, int* d_jumpY,
    bool* d_visited, int maxIterations) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dirCount) return;

    int dx = d_dirX[idx];
    int dy = d_dirY[idx];
    d_foundJumpPoint[idx] = false;

    int x = currentX;
    int y = currentY;

    // Mark current position as visited
    d_visited[y * width + x] = true;

    for (int step = 1; step <= maxIterations; step++) {
        int nextX = x + dx;
        int nextY = y + dy;

        // Bounds check and obstacle check
        if (!isInBounds(nextX, nextY, width, height) || !isFree(d_grid, width, height, nextX, nextY)) {
            break;
        }

        int index = nextY * width + nextX;

        // Visited check - skip if already visited
        if (d_visited[index]) {
            break;
        }

        // Mark as visited
        d_visited[index] = true;

        // Goal check
        if (nextX == goalX && nextY == goalY) {
            d_foundJumpPoint[idx] = true;
            d_jumpX[idx] = nextX;
            d_jumpY[idx] = nextY;
            break;
        }

        // Forced neighbor check
        if (hasForced(d_grid, width, height, nextX, nextY, dx, dy)) {
            d_foundJumpPoint[idx] = true;
            d_jumpX[idx] = nextX;
            d_jumpY[idx] = nextY;
            break;
        }

        // Diagonal pruning - check for jump points along cardinal directions
        if (dx != 0 && dy != 0) {
            // Check horizontal jump point
            if (hasForced(d_grid, width, height, nextX + dx, nextY, dx, 0) ||
                (nextX + dx == goalX && nextY == goalY)) {
                d_foundJumpPoint[idx] = true;
                d_jumpX[idx] = nextX;
                d_jumpY[idx] = nextY;
                break;
            }

            // Check vertical jump point
            if (hasForced(d_grid, width, height, nextX, nextY + dy, 0, dy) ||
                (nextX == goalX && nextY + dy == goalY)) {
                d_foundJumpPoint[idx] = true;
                d_jumpX[idx] = nextX;
                d_jumpY[idx] = nextY;
                break;
            }
        }

        // Continue in the same direction
        x = nextX;
        y = nextY;
    }
}

std::vector<std::pair<int, int>> JPSCuda::findPath() {
    // Grid setup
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

    // JPS data structures
    std::priority_queue<Node> openSet;
    std::unordered_map<std::pair<int, int>, float> gScore;
    std::unordered_map<std::pair<int, int>, std::pair<int, int>> cameFrom;
    std::unordered_map<std::pair<int, int>, bool> closedSet;

    // Initialize start node
    openSet.push(Node(start.first, start.second, 0.0f, heuristic(start.first, start.second)));
    gScore[start] = 0.0f;

    // Device memory for JPS
    thrust::device_vector<bool> d_visited(grid.getWidth() * grid.getHeight(), false);
    thrust::device_vector<bool> d_foundJumpPoint(h_dirX.size());
    thrust::device_vector<int> d_jumpX(h_dirX.size());
    thrust::device_vector<int> d_jumpY(h_dirX.size());

    // Max iterations (limit to grid dimensions)
    int maxIterations = std::max(grid.getWidth(), grid.getHeight()) * 2;

    // CUDA kernel configuration
    int threadsPerBlock = 256;
    int blocksPerGrid = (h_dirX.size() + threadsPerBlock - 1) / threadsPerBlock;

    while (!openSet.empty()) {
        Node current = openSet.top();
        openSet.pop();
        std::pair<int, int> currentPos = { current.x, current.y };

        // Skip if already processed
        if (closedSet[currentPos]) continue;

        // Mark as processed
        closedSet[currentPos] = true;

        // Goal check
        if (current.x == goal.first && current.y == goal.second) {
            return reconstructPath(cameFrom);
        }

        // Reset visited array for this iteration
        thrust::fill(d_visited.begin(), d_visited.end(), false);

        // Launch kernel
        findJumpPointsKernel << <blocksPerGrid, threadsPerBlock >> > (
            thrust::raw_pointer_cast(d_grid.data()), grid.getWidth(), grid.getHeight(),
            current.x, current.y,
            thrust::raw_pointer_cast(d_dirX.data()), thrust::raw_pointer_cast(d_dirY.data()), h_dirX.size(),
            goal.first, goal.second,
            thrust::raw_pointer_cast(d_foundJumpPoint.data()),
            thrust::raw_pointer_cast(d_jumpX.data()),
            thrust::raw_pointer_cast(d_jumpY.data()),
            thrust::raw_pointer_cast(d_visited.data()),
            maxIterations);

        // Wait for kernel to complete
        cudaDeviceSynchronize();

        // Check for CUDA errors
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
            return {}; // Return empty path on error
        }

        // Process results
        thrust::host_vector<bool> h_foundJumpPoint = d_foundJumpPoint;
        thrust::host_vector<int> h_jumpX = d_jumpX;
        thrust::host_vector<int> h_jumpY = d_jumpY;

        for (int i = 0; i < h_dirX.size(); i++) {
            if (h_foundJumpPoint[i]) {
                int newX = h_jumpX[i];
                int newY = h_jumpY[i];
                std::pair<int, int> jumpPos = { newX, newY };

                // Skip if already in closed set
                if (closedSet[jumpPos]) continue;

                // Calculate movement cost (diagonal-aware)
                float dx = std::abs(newX - current.x);
                float dy = std::abs(newY - current.y);
                float moveCost;

                // More accurate diagonal cost calculation
                if (dx > 0 && dy > 0) {
                    // Diagonal movement: sqrt(2) per diagonal step
                    float diagonalSteps = std::min(dx, dy);
                    float straightSteps = std::max(dx, dy) - diagonalSteps;
                    moveCost = diagonalSteps * 1.414f + straightSteps;
                }
                else {
                    // Straight movement
                    moveCost = dx + dy;
                }

                float tentativeG = gScore[currentPos] + moveCost;

                if (gScore.find(jumpPos) == gScore.end() || tentativeG < gScore[jumpPos]) {
                    cameFrom[jumpPos] = currentPos;
                    gScore[jumpPos] = tentativeG;
                    float h = heuristic(newX, newY);
                    openSet.push(Node(newX, newY, tentativeG, h));
                }
            }
        }
    }

    return {};  // No path found
}