#include <iostream>
#include <chrono>
#include <string>
#include <iomanip>
#include "Grid.h"
#include "AStarSequential.h"
#include "JPSSequential.h"
#include "AStarOpenMP.h"
#include "JPSOpenMP.h"
#include "AStarCUDA.cuh"
#include "JPSCuda.cuh"

// Function to measure execution time of any function
template<typename Func>
double measureExecutionTime(Func func) {
    auto start = std::chrono::high_resolution_clock::now();
    func();
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration = end - start;
    return duration.count(); // Return time in milliseconds
}

// Function to print path statistics
void printPathStats(const std::string& algorithm, const std::vector<std::pair<int, int>>& path, double time) {
    std::cout << "Algorithm: " << algorithm << std::endl;
    std::cout << "Path found: " << (path.empty() ? "No" : "Yes") << std::endl;
    if (!path.empty()) {
        std::cout << "Path length: " << path.size() << std::endl;
    }
    std::cout << "Execution time: " << std::fixed << std::setprecision(2) << time << " ms" << std::endl;
    std::cout << "-----------------------------------" << std::endl;
}

int main() {
    // Grid parameters setup - modify for different grids and obstacles percentage
    int width = 150;
    int height = 150;
    float obstaclePercentage = 0.5f;

    /*
    std::cout << "Enter map dimensions:" << endl;
    std::cout << "Map width: ";
    std::cin >> width;
    std::cout << "Map height: ";
    std::cin >> height;
    std::cout << "Enter obstacle percentage (0.0f - 1.0f): "
    std::cin >> obstaclePercentage;
    std::cout << "-----------------------------------" << std::endl;
    */

    // Create and initialize the grid
    Grid grid(width, height);
    grid.Grid::generateRandom(obstaclePercentage);

    // Define start and goal positions
    std::pair<int, int> start = { 0, 0 };
    std::pair<int, int> goal = { width - 1, height - 1 };

    // Ensure start and goal are not obstacles
    grid.setFree(start.first, start.second);
    grid.setFree(goal.first, goal.second);

    // Print grid info
    std::cout << "Grid size: " << width << "x" << height << std::endl;
    std::cout << "Obstacle percentage: " << obstaclePercentage * 100 << "%" << std::endl;
    std::cout << "Start position: (" << start.first << ", " << start.second << ")" << std::endl;
    std::cout << "Goal position: (" << goal.first << ", " << goal.second << ")" << std::endl;
    std::cout << "-----------------------------------" << std::endl;

    // Validate positions
    if (start.first < 0 || start.first >= width || start.second < 0 || start.second >= height ||
        goal.first < 0 || goal.first >= width || goal.second >= height) {
        std::cerr << "Invalid start or goal!" << std::endl;
        return 1;
    }

    // Test A* Sequential
    std::vector<std::pair<int, int>> astarSeqPath;
    double astarSeqTime = measureExecutionTime([&]() {
        AStarSequential astar(grid, start, goal);
        astarSeqPath = astar.findPath();
        });
    printPathStats("A* Sequential", astarSeqPath, astarSeqTime);

    // Test JPS Sequential
    std::vector<std::pair<int, int>> jpsSeqPath;
    double jpsSeqTime = measureExecutionTime([&]() {
        JPSSequential jps(grid, start, goal);
        jpsSeqPath = jps.findPath();
        });
    printPathStats("JPS Sequential", jpsSeqPath, jpsSeqTime);

    // Test A* OpenMP
    std::vector<std::pair<int, int>> astarOmpPath;
    double astarOmpTime = measureExecutionTime([&]() {
        AStarOpenMP astarOmp(grid, start, goal);
        astarOmpPath = astarOmp.findPath();
        });
    printPathStats("A* OpenMP", astarOmpPath, astarOmpTime);

    // Test JPS OpenMP
    std::vector<std::pair<int, int>> jpsOmpPath;
    double jpsOmpTime = measureExecutionTime([&]() {
        JPSOpenMP jpsOmp(grid, start, goal);
        jpsOmpPath = jpsOmp.findPath();
        });
    printPathStats("JPS OpenMP", jpsOmpPath, jpsOmpTime);

    // Test A* CUDA
    std::vector<std::pair<int, int>> astarCudaPath;
    double astarCudaTime = measureExecutionTime([&]() {
        AStarCUDA astarCuda(grid, start, goal);
        astarCudaPath = astarCuda.findPath();
        });
    printPathStats("A* CUDA", astarCudaPath, astarCudaTime);

    // Test JPS CUDA
    std::vector<std::pair<int, int>> jpsCudaPath;
    double jpsCudaTime = measureExecutionTime([&]() {
        JPSCuda jpsCuda(grid, start, goal);
        jpsCudaPath = jpsCuda.findPath();
        });
    printPathStats("JPS CUDA", jpsCudaPath, jpsCudaTime);

    // Print speedup comparisons
    std::cout << "Speedup Comparisons:" << std::endl;
    std::cout << "A* OpenMP vs Sequential: " << std::fixed << std::setprecision(2)
        << astarSeqTime / astarOmpTime << "x" << std::endl;
    std::cout << "JPS OpenMP vs Sequential: " << std::fixed << std::setprecision(2)
        << jpsSeqTime / jpsOmpTime << "x" << std::endl;
    std::cout << "A* CUDA vs Sequential: " << std::fixed << std::setprecision(2)
        << astarSeqTime / astarCudaTime << "x" << std::endl;
    std::cout << "JPS CUDA vs Sequential: " << std::fixed << std::setprecision(2)
        << jpsSeqTime / jpsCudaTime << "x" << std::endl;
    std::cout << "-----------------------------------" << std::endl;

    // Compare JPS vs A* in each implementation
    std::cout << "Algorithm Comparisons:" << std::endl;
    std::cout << "JPS vs A* (Sequential): " << std::fixed << std::setprecision(2)
        << astarSeqTime / jpsSeqTime << "x" << std::endl;
    std::cout << "JPS vs A* (OpenMP): " << std::fixed << std::setprecision(2)
        << astarOmpTime / jpsOmpTime << "x" << std::endl;
    std::cout << "JPS vs A* (CUDA): " << std::fixed << std::setprecision(2)
        << astarCudaTime / jpsCudaTime << "x" << std::endl;

    return 0;
}