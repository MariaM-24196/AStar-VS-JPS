#pragma once
#include "PathFinder.h"
#include <omp.h>

class AStarOpenMP : public PathFinder {
public:
    AStarOpenMP(const Grid& g, std::pair<int, int> s, std::pair<int, int> e)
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
            bool isProcessed = false;
#pragma omp critical(closedSet_access)
            {
                auto it = closedSet.find(currentPos);
                if (it != closedSet.end()) {
                    isProcessed = it->second;
                }
            }

            if (isProcessed) {
                continue;
            }

            // Mark as processed
#pragma omp critical(closedSet_access)
            {
                closedSet[currentPos] = true;
            }

            // Check if we reached the goal
            if (current.x == goal.first && current.y == goal.second) {
                return reconstructPath(cameFrom);
            }

            // Temporary storage for new nodes
            std::vector<Node> newNodes;
            newNodes.reserve(directions.size());

            // Explore neighbors in parallel
#pragma omp parallel
            {
                std::vector<Node> threadNodes;
                float currentGScore;

#pragma omp critical(gScore_access)
                {
                    currentGScore = gScore[currentPos];
                }

#pragma omp for nowait
                for (int i = 0; i < directions.size(); i++) {
                    const auto& dir = directions[i];
                    int newX = current.x + dir.first;
                    int newY = current.y + dir.second;
                    std::pair<int, int> neighborPos = { newX, newY };

                    // Skip if obstacle
                    if (grid.isObstacle(newX, newY)) {
                        continue;
                    }

                    // Skip if already processed
                    bool isNeighborProcessed = false;
#pragma omp critical(closedSet_access)
                    {
                        auto it = closedSet.find(neighborPos);
                        if (it != closedSet.end()) {
                            isNeighborProcessed = it->second;
                        }
                    }

                    if (isNeighborProcessed) {
                        continue;
                    }

                    // Calculate movement cost (diagonal movement costs more)
                    float moveCost = (dir.first != 0 && dir.second != 0) ? 1.414f : 1.0f;
                    float tentativeG = currentGScore + moveCost;

                    // If this path is better than any previous one
                    bool better = false;
#pragma omp critical(gScore_access)
                    {
                        auto it = gScore.find(neighborPos);
                        if (it == gScore.end() || tentativeG < it->second) {
                            better = true;
                            cameFrom[neighborPos] = currentPos;
                            gScore[neighborPos] = tentativeG;
                        }
                    }

                    if (better) {
                        float h = heuristic(newX, newY);
                        threadNodes.push_back(Node(newX, newY, tentativeG, h));
                    }
                }

                // Combine results
#pragma omp critical(newNodes_access)
                {
                    newNodes.insert(newNodes.end(), threadNodes.begin(), threadNodes.end());
                }
            }

            // Add all new nodes to the open set
            for (const auto& node : newNodes) {
                openSet.push(node);
            }
        }

        // No path found
        return {};
    }
};