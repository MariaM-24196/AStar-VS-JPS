#pragma once
#include "PathFinder.h"

class AStarSequential : public PathFinder {
public:
    AStarSequential(const Grid& g, std::pair<int, int> s, std::pair<int, int> e)
        : PathFinder(g, s, e) {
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

            // Explore neighbors
            for (const auto& dir : directions) {
                int newX = current.x + dir.first;
                int newY = current.y + dir.second;
                std::pair<int, int> neighborPos = { newX, newY };

                // Skip if obstacle or already processed
                if (grid.isObstacle(newX, newY) || closedSet[neighborPos]) {
                    continue;
                }

                // Calculate movement cost (diagonal movement costs more)
                float moveCost = (dir.first != 0 && dir.second != 0) ? 1.414f : 1.0f;
                float tentativeG = gScore[currentPos] + moveCost;

                // If this path is better than any previous one
                if (gScore.find(neighborPos) == gScore.end() || tentativeG < gScore[neighborPos]) {
                    cameFrom[neighborPos] = currentPos;
                    gScore[neighborPos] = tentativeG;
                    float h = heuristic(newX, newY);
                    openSet.push(Node(newX, newY, tentativeG, h));
                }
            }
        }

        // No path found
        return {};
    }
};
