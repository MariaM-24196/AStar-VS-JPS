#pragma once
#include "PathFinder.h"
#include <omp.h>
#include <queue>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <limits>

class JPSOpenMP : public PathFinder {
private:
    // Data structures protected with locks
    std::unordered_map<std::pair<int, int>, bool> visited;
    omp_lock_t visitedLock;

    // Depth limit for stack overflow avoidance
    const int MAX_JUMP_DISTANCE = 1000;

public:
    JPSOpenMP(const Grid& g, std::pair<int, int> s, std::pair<int, int> e)
        : PathFinder(g, s, e) {
        omp_init_lock(&visitedLock);
    }

    ~JPSOpenMP() {
        omp_destroy_lock(&visitedLock);
    }

    bool hasForced(int x, int y, int dx, int dy) const {
        // Check for forced neighbours existance
        if (dx != 0 && dy != 0) {
            // Diagonal direction
            return (grid.isObstacle(x - dx, y) && grid.isFree(x - dx, y + dy)) ||
                (grid.isObstacle(x, y - dy) && grid.isFree(x + dx, y - dy));
        }
        else if (dx != 0) {
            // Horizontal direction
            return (grid.isObstacle(x, y + 1) && grid.isFree(x + dx, y + 1)) ||
                (grid.isObstacle(x, y - 1) && grid.isFree(x + dx, y - 1));
        }
        else if (dy != 0) {
            // Vertical direction
            return (grid.isObstacle(x + 1, y) && grid.isFree(x + 1, y + dy)) ||
                (grid.isObstacle(x - 1, y) && grid.isFree(x - 1, y + dy));
        }
        return false;
    }

    // Iterative implementation for jump function for recursivity avoidance
    std::pair<int, int> jumpIterative(int x, int y, int dx, int dy, std::unordered_map<std::pair<int, int>, bool>& localVisited) {
        int steps = 0;

        while (steps < MAX_JUMP_DISTANCE) {
            steps++;

            int nextX = x + dx;
            int nextY = y + dy;
            std::pair<int, int> nextPos = { nextX, nextY };

            // Check if position is valid
            if (!grid.isFree(nextX, nextY)) {
                return { -1, -1 };
            }

            // Check if node has been visited
            if (localVisited.find(nextPos) != localVisited.end() && localVisited[nextPos]) {
                return { -1, -1 };
            }

            localVisited[nextPos] = true;

            // Check if destination has been reached
            if (nextX == goal.first && nextY == goal.second) {
                return nextPos;
            }

            // Check forced neighbours existance
            if (hasForced(nextX, nextY, dx, dy)) {
                return nextPos;
            }

            // Check diagonal directions
            if (dx != 0 && dy != 0) {
                // Check jump points on horizontal direction
                std::pair<int, int> jumpH = jumpIterative(nextX, nextY, dx, 0, localVisited);
                if (jumpH.first != -1) {
                    return nextPos;
                }

                // Check jump points on vertical direction
                std::pair<int, int> jumpV = jumpIterative(nextX, nextY, 0, dy, localVisited);
                if (jumpV.first != -1) {
                    return nextPos;
                }
            }

            // Continue searching in the same direction
            x = nextX;
            y = nextY;
        }

        // No jump point found in step limit
        return { -1, -1 };
    }

    std::vector<std::pair<int, int>> findPath() override {
        std::priority_queue<Node> openSet;
        std::unordered_map<std::pair<int, int>, float> gScore;
        std::unordered_map<std::pair<int, int>, std::pair<int, int>> cameFrom;
        std::unordered_map<std::pair<int, int>, bool> closedSet;

        // Initialize start node
        openSet.push(Node(start.first, start.second, 0.0f, heuristic(start.first, start.second)));
        gScore[start] = 0.0f;

        while (!openSet.empty()) {
            Node current = openSet.top();
            openSet.pop();
            std::pair<int, int> currentPos = { current.x, current.y };

            // Check if node has been processed
            if (closedSet.find(currentPos) != closedSet.end() && closedSet[currentPos]) {
                continue;
            }

            closedSet[currentPos] = true;

            // Check if destination has been reached
            if (current.x == goal.first && current.y == goal.second) {
                return reconstructPath(cameFrom);
            }

            // Vector for storing results for each thread
            std::vector<std::pair<std::pair<int, int>, std::pair<int, int>>> jumpResults(directions.size(), { {-1, -1}, {-1, -1} });
            std::vector<float> moveCosts(directions.size(), 0.0f);

#pragma omp parallel for
            for (int i = 0; i < directions.size(); i++) {
                const auto& dir = directions[i];
                int dx = dir.first;
                int dy = dir.second;

                // Create local copy for visited for this thread
                std::unordered_map<std::pair<int, int>, bool> threadLocalVisited;

                // Mark current position as visited
                threadLocalVisited[currentPos] = true;

                // Search jump points
                auto jumpPoint = jumpIterative(current.x, current.y, dx, dy, threadLocalVisited);

                if (jumpPoint.first != -1) {
                    std::pair<int, int> jp = jumpPoint;

                    // Calculate movement cost (taking diagonals into account)
                    float dx_abs = std::abs(jp.first - current.x);
                    float dy_abs = std::abs(jp.second - current.y);
                    float moveCost = std::sqrt(dx_abs * dx_abs + dy_abs * dy_abs);

                    // Store result for future processing
                    jumpResults[i] = { jp, currentPos };
                    moveCosts[i] = moveCost;
                }
            }

            // Process results outside parallel region
            for (int i = 0; i < directions.size(); i++) {
                auto jp = jumpResults[i].first;
                auto fromPos = jumpResults[i].second;

                if (jp.first != -1) {
                    float tentativeG = gScore[currentPos] + moveCosts[i];

                    // Update gScore and cameFrom if better path found
                    if (gScore.find(jp) == gScore.end() || tentativeG < gScore[jp]) {
                        cameFrom[jp] = fromPos;
                        gScore[jp] = tentativeG;

                        // Add new node in openSet
                        float h = heuristic(jp.first, jp.second);
                        openSet.push(Node(jp.first, jp.second, tentativeG, h));
                    }
                }
            }
        }

        // No path found
        return {};
    }
};
