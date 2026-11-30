"""
AgriGenius - A* Search Demonstration Module (Unit 2 AIML Theory Syllabus)
========================================================================
Implements the A* Heuristic Search Algorithm for Agricultural Resource Navigation:
- Node evaluation function: f(n) = g(n) + h(n)
  * g(n): Exact cost from start (Farmer's Field) to node n.
  * h(n): Admissible heuristic (Manhattan or Euclidean distance) from node n to Goal (Krishi Vigyan Kendra - KVK).
  * f(n): Estimated total lowest cost through node n.
- Features dynamic grid navigation, obstacle placement (flooded canals, steep topography),
  priority queue state tracking, and path visualization.
"""

import heapq
import numpy as np
from typing import List, Tuple, Dict, Set, Optional, Any


class AStarGridSearch:
    """
    A* Heuristic Search for Agricultural Route Navigation.
    """

    def __init__(self, rows: int = 12, cols: int = 12):
        self.rows = rows
        self.cols = cols
        self.grid = np.zeros((rows, cols), dtype=int)  # 0: Open, 1: Obstacle

    def set_obstacle(self, r: int, c: int):
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self.grid[r, c] = 1

    def clear_obstacles(self):
        self.grid.fill(0)

    @staticmethod
    def heuristic(a: Tuple[int, int], b: Tuple[int, int], metric: str = "manhattan") -> float:
        if metric == "euclidean":
            return float(np.hypot(a[0] - b[0], a[1] - b[1]))
        # Default: Manhattan distance (L1 norm) - admissible on 4-directional grid
        return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))

    def search(self, start: Tuple[int, int], goal: Tuple[int, int],
               heuristic_metric: str = "manhattan") -> Dict[str, Any]:
        """
        Executes A* search from start to goal.
        Returns path, explored nodes, costs, and step-by-step logs.
        """
        if start == goal:
            return {"path": [start], "cost": 0.0, "explored_count": 1, "success": True}

        # Priority queue stores tuples: (f_score, g_score, current_node)
        open_set = []
        heapq.heappush(open_set, (0.0 + self.heuristic(start, goal, heuristic_metric), 0.0, start))

        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        g_score: Dict[Tuple[int, int], float] = {start: 0.0}
        f_score: Dict[Tuple[int, int], float] = {start: self.heuristic(start, goal, heuristic_metric)}
        
        open_set_hash = {start}
        closed_set: Set[Tuple[int, int]] = set()
        explored_order: List[Tuple[int, int]] = []

        # 4-directional cardinal movement (Up, Down, Left, Right)
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while open_set:
            current_f, current_g, current = heapq.heappop(open_set)
            open_set_hash.discard(current)

            if current in closed_set:
                continue
            closed_set.add(current)
            explored_order.append(current)

            if current == goal:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return {
                    "success": True,
                    "path": path,
                    "cost": g_score[goal],
                    "explored_order": explored_order,
                    "explored_count": len(closed_set),
                    "g_scores": g_score,
                    "f_scores": f_score
                }

            for dr, dc in directions:
                neighbor = (current[0] + dr, current[1] + dc)
                nr, nc = neighbor

                # Grid boundary check
                if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                    continue
                # Obstacle check
                if self.grid[nr, nc] == 1:
                    continue

                tentative_g = current_g + 1.0  # Unit step cost

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    h_val = self.heuristic(neighbor, goal, heuristic_metric)
                    f_val = tentative_g + h_val
                    f_score[neighbor] = f_val

                    if neighbor not in open_set_hash:
                        heapq.heappush(open_set, (f_val, tentative_g, neighbor))
                        open_set_hash.add(neighbor)

        return {
            "success": False,
            "path": [],
            "cost": float("inf"),
            "explored_order": explored_order,
            "explored_count": len(closed_set),
            "message": "No valid route exists due to obstacles blocking the path."
        }
