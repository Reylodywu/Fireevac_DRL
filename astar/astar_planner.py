import numpy as np
import heapq
import math


class AStarPlanner:
    def __init__(self, building_manager, resolution=0.25):
        """
        :param building_manager: 你的 BuildingManager 实例
        :param resolution: 网格分辨率 (米/格)，建议 0.2 或 0.25
        """
        self.bm = building_manager
        self.resolution = resolution

        # 1. 自动从 BuildingManager 获取地图尺寸
        self.width = self.bm.grid_size_x
        self.height = self.bm.grid_size_y

        # 2. 计算网格行列数 (向上取整)
        self.grid_w = int(np.ceil(self.width / self.resolution)) + 1
        self.grid_h = int(np.ceil(self.height / self.resolution)) + 1

        # 3. 初始化地图 (0=空闲, 1=障碍)
        self.grid_map = np.zeros((self.grid_w, self.grid_h), dtype=np.int8)

        # 4. 执行光栅化 (将矢量墙壁转为栅格)
        self._build_grid_map()

    def _pos_to_grid(self, pos):
        """ 真实坐标 -> 网格索引 """
        gx = int(pos[0] / self.resolution)
        gy = int(pos[1] / self.resolution)
        gx = max(0, min(gx, self.grid_w - 1))
        gy = max(0, min(gy, self.grid_h - 1))
        return (gx, gy)

    def _grid_to_pos(self, gx, gy):
        """ 网格索引 -> 真实坐标中心 """
        x = (gx * self.resolution) + (self.resolution / 2.0)
        y = (gy * self.resolution) + (self.resolution / 2.0)
        return np.array([x, y])

    def _build_grid_map(self):
        """ 核心：读取 BuildingManager 数据并映射到网格 """
        print(f"[A*] Building Map... Size: {self.width}x{self.height}, Grid: {self.grid_w}x{self.grid_h}")

        # --- 1. 填充矩形障碍物 (实心) ---
        if hasattr(self.bm, 'obs_rects_array') and len(self.bm.obs_rects_array) > 0:
            for r in self.bm.obs_rects_array:
                # r: [x_min, y_min, x_max, y_max]
                x_start = int(np.floor(r[0] / self.resolution))
                x_end = int(np.ceil(r[2] / self.resolution))
                y_start = int(np.floor(r[1] / self.resolution))
                y_end = int(np.ceil(r[3] / self.resolution))

                # 边界保护
                x_start = max(0, x_start);
                x_end = min(self.grid_w, x_end)
                y_start = max(0, y_start);
                y_end = min(self.grid_h, y_end)

                self.grid_map[x_start:x_end, y_start:y_end] = 1

        # --- 2. 填充线段/墙壁 (static_lines) ---
        # 你的代码里 static_lines 包含了墙壁和障碍物边缘，这里再次描绘以确保边缘清晰
        if hasattr(self.bm, 'static_lines') and self.bm.static_lines is not None:
            for line in self.bm.static_lines:
                p1 = line[0]  # [x, y]
                p2 = line[1]  # [x, y]

                dist = np.linalg.norm(p2 - p1)
                if dist < 1e-6: continue

                # 采样步长设为分辨率的一半，防止漏点
                steps = int(np.ceil(dist / (self.resolution / 2.0)))

                for t in np.linspace(0, 1, steps):
                    p = p1 + (p2 - p1) * t
                    gx, gy = self._pos_to_grid(p)
                    self.grid_map[gx, gy] = 1

    def _heuristic(self, node_a, node_b):
        return math.hypot(node_a[0] - node_b[0], node_a[1] - node_b[1])

    def plan(self, start_pos, end_pos):
        start_node = self._pos_to_grid(start_pos)
        end_node = self._pos_to_grid(end_pos)

        # 检查起点/终点是否撞墙
        if self.grid_map[start_node[0], start_node[1]] == 1:
            print(f"[A*] Error: Start position {start_pos} is inside an obstacle!")
            return None
        if self.grid_map[end_node[0], end_node[1]] == 1:
            print(f"[A*] Error: End position {end_pos} is inside an obstacle!")
            return None

        open_set = []
        heapq.heappush(open_set, (0, start_node))
        came_from = {}
        g_score = {start_node: 0}

        # 8方向移动: (dx, dy, cost)
        movements = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)
        ]

        while open_set:
            current_cost, current = heapq.heappop(open_set)

            if current == end_node:
                return self._reconstruct_path(came_from, current)

            for dx, dy, move_cost in movements:
                neighbor = (current[0] + dx, current[1] + dy)

                # 越界检查
                if not (0 <= neighbor[0] < self.grid_w and 0 <= neighbor[1] < self.grid_h):
                    continue
                # 碰撞检查
                if self.grid_map[neighbor[0], neighbor[1]] == 1:
                    continue

                tentative_g_score = g_score[current] + move_cost

                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    g_score[neighbor] = tentative_g_score
                    f_score = tentative_g_score + self._heuristic(neighbor, end_node)
                    heapq.heappush(open_set, (f_score, neighbor))
                    came_from[neighbor] = current

        print("[A*] No path found.")
        return None

    def _reconstruct_path(self, came_from, current):
        path_indices = [current]
        while current in came_from:
            current = came_from[current]
            path_indices.append(current)
        path_indices.reverse()
        return np.array([self._grid_to_pos(gx, gy) for gx, gy in path_indices])