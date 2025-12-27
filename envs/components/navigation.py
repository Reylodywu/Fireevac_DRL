import numpy as np
from heapq import heappush, heappop
from scipy.interpolate import RegularGridInterpolator


class NavigationSystem:
    def __init__(self, grid_size_x, grid_size_y, exits, building_manager):
        self.grid_size_x = grid_size_x
        self.grid_size_y = grid_size_y
        self.exits = exits
        self.building = building_manager

        self.distance_fields = {}
        self.merged_interpolator = None
        self.max_pathfinding_distance = 0

        # 预计算
        self._precompute_distance_field()

    def _precompute_distance_field(self):
        W, H = self.grid_size_x, self.grid_size_y
        DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0),
                (1, 1), (1, -1), (-1, 1), (-1, -1)]
        BASE_COST = np.array([1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414])

        self.distance_fields = {}
        self.max_pathfinding_distance = 0

        for exit_pos in sorted(self.exits, key=tuple):
            ex, ey = int(exit_pos[0]), int(exit_pos[1])
            distances = np.full((H, W), np.inf, dtype=np.float64)
            distances[ey, ex] = 0.0
            queue = [(0.0, 0, ex, ey)]  # dist, counter, x, y

            while queue:
                dist, _, x, y = heappop(queue)
                if dist > distances[y, x]: continue

                for i, (dx, dy) in enumerate(DIRS):
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < W and 0 <= ny < H): continue
                    if self.building._is_wall_collision(np.array([nx, ny]), False): continue
                    if (abs(dx) + abs(dy) == 2) and self._is_diagonal_blocked(x, y, dx, dy): continue

                    ndist = dist + BASE_COST[i]
                    if ndist < distances[ny, nx]:
                        distances[ny, nx] = ndist
                        heappush(queue, (ndist, 0, nx, ny))

            self.distance_fields[tuple(exit_pos)] = distances
            valid_mask = np.isfinite(distances)
            if valid_mask.any():
                self.max_pathfinding_distance = max(self.max_pathfinding_distance, float(distances[valid_mask].max()))

        self._precompute_merged_distance_field()

    def _precompute_merged_distance_field(self):
        valid_fields = [self.distance_fields[tuple(e)] for e in self.exits]
        merged_field = np.min(valid_fields, axis=0)
        interpolator_field = self._fill_inf_with_estimates(merged_field)

        x_coords = np.arange(self.grid_size_x)
        y_coords = np.arange(self.grid_size_y)
        self.merged_interpolator = RegularGridInterpolator(
            (y_coords, x_coords), interpolator_field, method='linear', bounds_error=False, fill_value=None
        )

    def _fill_inf_with_estimates(self, field):
        filled_field = field.copy()
        inf_mask = np.isinf(field)
        valid_mask = ~inf_mask
        if not np.any(inf_mask): return filled_field

        valid_coords = np.argwhere(valid_mask)
        inf_coords = np.argwhere(inf_mask)
        for inf_y, inf_x in inf_coords:
            distances = np.abs(valid_coords[:, 0] - inf_y) + np.abs(valid_coords[:, 1] - inf_x)
            nearest_idx = np.argmin(distances)
            nearest_y, nearest_x = valid_coords[nearest_idx]
            filled_field[inf_y, inf_x] = field[nearest_y, nearest_x] + distances[nearest_idx]
        return filled_field

    def _is_diagonal_blocked(self, x, y, dx, dy):
        if abs(dx) + abs(dy) != 2: return False
        adjacent1 = np.array([float(x + dx), float(y)])
        adjacent2 = np.array([float(x), float(y + dy)])
        return self.building._is_wall_collision(adjacent1, False) and \
            self.building._is_wall_collision(adjacent2, False)

    def get_pathfinding_distance(self, pos):
        x, y = pos[0], pos[1]
        if not (0 <= x < self.grid_size_x and 0 <= y < self.grid_size_y): return np.inf
        return self.merged_interpolator([y, x])[0]