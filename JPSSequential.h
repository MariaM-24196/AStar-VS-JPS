#pragma once
#include "PathFinder.h"

class JPSSequential : public PathFinder {
public:
    JPSSequential(const Grid& g, std::pair<int, int> s, std::pair<int, int> e)
        : PathFinder(g, s, e) {
    }

    bool hasForced(int x, int y, int dx, int dy) const {
        auto isInBounds = [&](int x, int y) {
            return x >= 0 && x < grid.getWidth() && y >= 0 && y < grid.getHeight();
            };

        if (dx != 0 && dy != 0) {
            // Diagonal direction
            if ((isInBounds(x - dx, y) && isInBounds(x - dx, y + dy)) &&
                grid.isObstacle(x - dx, y) && grid.isFree(x - dx, y + dy)) {
                return true;
            }
            if ((isInBounds(x, y - dy) && isInBounds(x + dx, y - dy)) &&
                grid.isObstacle(x, y - dy) && grid.isFree(x + dx, y - dy)) {
                return true;
            }
        }
        else if (dx != 0) {
            // Horizontal direction
            if ((isInBounds(x, y + 1) && isInBounds(x + dx, y + 1)) &&
                grid.isObstacle(x, y + 1) && grid.isFree(x + dx, y + 1)) {
                return true;
            }
            if ((isInBounds(x, y - 1) && isInBounds(x + dx, y - 1)) &&
                grid.isObstacle(x, y - 1) && grid.isFree(x + dx, y - 1)) {
                return true;
            }
        }
        else if (dy != 0) {
            // Vertical direction
            if ((isInBounds(x + 1, y) && isInBounds(x + 1, y + dy)) &&
                grid.isObstacle(x + 1, y) && grid.isFree(x + 1, y + dy)) {
                return true;
            }
            if ((isInBounds(x - 1, y) && isInBounds(x - 1, y + dy)) &&
                grid.isObstacle(x - 1, y) && grid.isFree(x - 1, y + dy)) {
                return true;
            }
        }
        return false;
    }

    std::pair<int, int> jump(int x, int y, int dx, int dy,
        std::unordered_map<std::pair<int, int>, bool>& visited) {

        int nextX = x + dx;
        int nextY = y + dy;

        // Out of bounds
        if (nextX < 0 || nextX >= grid.getWidth() || nextY < 0 || nextY >= grid.getHeight()) {
            return { -1, -1 };
        }

        std::pair<int, int> nextPos = { nextX, nextY };

        // Obstacle
        if (grid.isObstacle(nextX, nextY)) {
            return { -1, -1 };
        }

        // Goal
        if (nextX == goal.first && nextY == goal.second) {
            return nextPos;
        }

        // Forced neighbor
        if (hasForced(nextX, nextY, dx, dy)) {
            return nextPos;
        }

        // Diagonal direction
        if (dx != 0 && dy != 0) {
            auto jumpX = jump(nextX, nextY, dx, 0, visited);
            auto jumpY = jump(nextX, nextY, 0, dy, visited);
            if (jumpX.first != -1 || jumpY.first != -1) {
                return nextPos;
            }
        }

        return jump(nextX, nextY, dx, dy, visited);
    }

    std::vector<std::pair<int, int>> findPath() override {
        std::priority_queue<Node> openSet;
        std::unordered_map<std::pair<int, int>, float> gScore;
        std::unordered_map<std::pair<int, int>, std::pair<int, int>> cameFrom;
        std::unordered_map<std::pair<int, int>, bool> closedSet;
        std::unordered_map<std::pair<int, int>, bool> visited;

        // Initialize start node
        openSet.push(Node(start.first, start.second, 0.0f, heuristic(start.first, start.second)));
        gScore[start] = 0.0f;
        visited[start] = true;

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

            // Identify successors using JPS
            for (const auto& dir : directions) {
                int dx = dir.first;
                int dy = dir.second;

                auto jumpPoint = jump(current.x, current.y, dx, dy, visited);

                if (jumpPoint.first != -1) {
                    int newX = jumpPoint.first;
                    int newY = jumpPoint.second;
                    std::pair<int, int> jumpPos = { newX, newY };

                    // Calculate movement cost (diagonal movement costs more)
                    float dx_abs = std::abs(newX - current.x);
                    float dy_abs = std::abs(newY - current.y);
                    float moveCost = std::max(dx_abs, dy_abs) + (std::sqrt(2.0f) - 1.0f) * std::min(dx_abs, dy_abs);
                    float tentativeG = gScore[currentPos] + moveCost;

                    // If this path is better than any previous one
                    if (gScore.find(jumpPos) == gScore.end() || tentativeG < gScore[jumpPos]) {
                        cameFrom[jumpPos] = currentPos;
                        gScore[jumpPos] = tentativeG;
                        float h = heuristic(newX, newY);
                        openSet.push(Node(newX, newY, tentativeG, h));
                    }
                }
            }
        }

        // No path found
        return {};
    }
};