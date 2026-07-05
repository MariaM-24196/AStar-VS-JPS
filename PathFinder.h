#pragma once
#include "Grid.h"
#include <vector>
#include <queue>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <functional>

struct Node {
    int x, y;
    float g; // Cost from start to current node
    float h; // Heuristic (estimated cost from current to goal)
    float f; // f = g + h

    Node(int _x, int _y, float _g = 0.0f, float _h = 0.0f)
        : x(_x), y(_y), g(_g), h(_h), f(_g + _h) {
    }

    bool operator==(const Node& other) const {
        return x == other.x && y == other.y;
    }

    bool operator<(const Node& other) const {
        return f > other.f; // For priority queue (min heap)
    }
};

namespace std {
    template <>
    struct hash<std::pair<int, int>> {
        size_t operator()(const std::pair<int, int>& p) const {
            return hash<int>()(p.first) ^ hash<int>()(p.second);
        }
    };
}

class PathFinder {
protected:
    const Grid& grid;
    std::pair<int, int> start;
    std::pair<int, int> goal;
    std::vector<std::pair<int, int>> directions;

public:
    PathFinder(const Grid& g, std::pair<int, int> s, std::pair<int, int> e)
        : grid(g), start(s), goal(e) {
        // 8 directions: N, NE, E, SE, S, SW, W, NW
        directions = {
            {0, -1}, {1, -1}, {1, 0}, {1, 1},
            {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}
        };
    }

    virtual ~PathFinder() = default;

    // Heuristic function (Euclidean distance)
    float heuristic(int x, int y) const {
        int dx = x - goal.first;
        int dy = y - goal.second;
        return std::sqrt(dx * dx + dy * dy);
    }

    // Abstract method to be implemented by derived classes
    virtual std::vector<std::pair<int, int>> findPath() = 0;

    // Method to reconstruct path from parent map
    std::vector<std::pair<int, int>> reconstructPath(
        const std::unordered_map<std::pair<int, int>, std::pair<int, int>>& cameFrom) const {

        std::vector<std::pair<int, int>> path;
        auto current = goal;

        while (current != start) {
            path.push_back(current);
            auto it = cameFrom.find(current);
            if (it == cameFrom.end()) {
                // No path found
                return {};
            }
            current = it->second;
        }

        path.push_back(start);
        std::reverse(path.begin(), path.end());
        return path;
    }
};