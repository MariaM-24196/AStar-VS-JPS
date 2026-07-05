#pragma once
#include <vector>
#include <iostream>
#include <fstream>
#include <random>
#include <string>

class Grid {
private:
    std::vector<std::vector<int>> grid;
    int width;
    int height;
    std::vector<std::vector<bool>> obstacles;

public:
    Grid(int w, int h) : width(w), height(h) {
        grid.resize(height, std::vector<int>(width, 0));
        obstacles.resize(height, std::vector<bool>(width, false));
    }


    void generateRandom(float obstaclePercentage) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                if (dis(gen) < obstaclePercentage) {
                    grid[y][x] = 1; // Obstacle
                }
                else {
                    grid[y][x] = 0; // Free space
                }
            }
        }
        // Ensure start and end points are free
        grid[0][0] = 0;
        grid[height - 1][width - 1] = 0;
    }

    void saveToFile(const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Failed to open file for writing: " << filename << std::endl;
            return;
        }

        file << height << " " << width << std::endl;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                file << grid[y][x] << " ";
            }
            file << std::endl;
        }
        file.close();
    }

    bool loadFromFile(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Failed to open file for reading: " << filename << std::endl;
            return false;
        }

        file >> height >> width;
        grid.resize(height, std::vector<int>(width));

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                file >> grid[y][x];
            }
        }
        file.close();
        return true;
    }

    bool isObstacle(int x, int y) const {
        if (x < 0 || x >= width || y < 0 || y >= height) {
            return true; // Out of bounds is considered an obstacle
        }
        return grid[y][x] == 1;
    }

    bool isFree(int x, int y) const {
        return !isObstacle(x, y);
    }

    int getWidth() const { return width; }
    int getHeight() const { return height; }

    void print() const {
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                std::cout << (grid[y][x] == 1 ? "?" : " ") << " ";
            }
            std::cout << std::endl;
        }
    }

    void markPath(const std::vector<std::pair<int, int>>& path) {
        for (const auto& point : path) {
            int x = point.first;
            int y = point.second;
            if (x >= 0 && x < width && y >= 0 && y < height) {
                grid[y][x] = 2; // Mark as path
            }
            else {
                std::cerr << "Warning: Path point (" << x << "," << y << ") is out of bounds" << std::endl;
            }
        }
    }


    void printWithPath() const {
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                if (grid[y][x] == 1) {
                    std::cout << "? "; // Obstacle
                }
                else if (grid[y][x] == 2) {
                    std::cout << "* "; // Path
                }
                else {
                    std::cout << "  "; // Free space
                }
            }
            std::cout << std::endl;
        }
    }
    void setFree(int x, int y) {
        if (x >= 0 && x < width && y >= 0 && y < height) {
            grid[y][x] = 0;  // 0 = free

        }
    }
    void setObstacle(int x, int y) {
        if (x >= 0 && x < width && y >= 0 && y < height) {
            grid[y][x] = 1;  // 1 = obstacle
        }
    }
};