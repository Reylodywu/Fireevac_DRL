import numpy as np


class BuildingManager:
    def __init__(self, grid_size_x, grid_size_y,agent_radius=0.3):
        self.grid_size_x = grid_size_x
        self.grid_size_y = grid_size_y
        self.AGENT_RADIUS = agent_radius
        self.EXIT_RADIUS = 0.5

        self.walls = []
        self.solid_obstacles = []
        self.static_lines = None
        self.static_line_starts = None
        self.static_line_vecs = None
        self.walls_numpy = []

        # 初始化结构
        self._generate_building_structure_subway()
        self._build_static_geometry()

    def _generate_building_structure_enhance(self):
        """生成建筑结构 - 简化版机场航站楼"""
        self.walls = []
        self.solid_obstacles = []

        # ==================== 外墙边界 ====================
        self.walls.append(((0, 0), (self.grid_size_x, 0)))
        self.walls.append(((0, self.grid_size_y), (self.grid_size_x, self.grid_size_y)))
        self.walls.append(((0, 0), (0, self.grid_size_y)))
        self.walls.append(((self.grid_size_x, 0), (self.grid_size_x, self.grid_size_y)))

        # ==================== 内部矩形障碍物 ====================
        # 左侧：安检区
        self.solid_obstacles.append({'x_min': 5, 'y_min': 8, 'x_max': 11, 'y_max': 16})
        self.solid_obstacles.append({'x_min': 5, 'y_min': 20, 'x_max': 11, 'y_max': 28})
        # 中央：主候机区
        self.solid_obstacles.append({'x_min': 18, 'y_min': 22, 'x_max': 29, 'y_max': 31})
        self.solid_obstacles.append({'x_min': 18, 'y_min': 5, 'x_max': 29, 'y_max': 14})
        self.solid_obstacles.append({'x_min': 33, 'y_min': 22, 'x_max': 44, 'y_max': 31})
        self.solid_obstacles.append({'x_min': 33, 'y_min': 5, 'x_max': 44, 'y_max': 14})
        # 右侧：商业服务区
        self.solid_obstacles.append({'x_min': 46, 'y_min': 8, 'x_max': 49, 'y_max': 15})
        self.solid_obstacles.append({'x_min': 46, 'y_min': 21, 'x_max': 49, 'y_max': 28})

        # ==================== 中央通道分隔墙 ====================
        self.walls.append(((12, 17), (31, 17)))
        self.walls.append(((35, 17), (45, 17)))

        # 在出口位置开门
        self._create_exits()

        # 预转换为numpy数组
        self.walls_numpy = []
        for wall_start, wall_end in self.walls:
            self.walls_numpy.append((
                np.array(wall_start, dtype=np.float64),
                np.array(wall_end, dtype=np.float64)
            ))

    import numpy as np

    def _generate_building_structure_subway(self):
        """
        生成建筑结构 - 进阶地铁站厅层 (全局结构柱版)
        修改点：
        1. 结构柱范围扩大至全图 (Global Scope)。
        2. 新增简单的碰撞检测，防止柱子生成在楼梯、售票机或闸机墙上。
        """
        self.walls = []
        self.solid_obstacles = []

        # ==================== 1. 基础参数定义 ====================
        grid_x = self.grid_size_x
        grid_y = self.grid_size_y
        center_x, center_y = grid_x / 2, grid_y / 2

        # 付费区尺寸
        paid_zone_width = grid_x * 0.7
        paid_zone_height = grid_y * 0.6

        # 付费区边界
        paid_x_min = center_x - paid_zone_width / 2
        paid_x_max = center_x + paid_zone_width / 2
        paid_y_min = center_y - paid_zone_height / 2
        paid_y_max = center_y + paid_zone_height / 2

        # 辅助函数：添加矩形障碍物
        def add_obstacle(x1, y1, x2, y2):
            self.solid_obstacles.append({
                'x_min': min(x1, x2), 'y_min': min(y1, y2),
                'x_max': max(x1, x2), 'y_max': max(y1, y2)
            })

        # ==================== 2. 外墙与出口 ====================
        self.walls.extend([
            ((0, 0), (grid_x, 0)), ((0, grid_y), (grid_x, grid_y)),
            ((0, 0), (0, grid_y)), ((grid_x, 0), (grid_x, grid_y))
        ])

        margin = 2
        # self.exits = [
        #     (margin, margin), (grid_x - margin, margin),
        #     (margin, grid_y - margin), (grid_x - margin, grid_y - margin)
        # ]
        self.exits = [(grid_x - margin, grid_y - margin)]

        # ==================== 3. 内部设施 (先生成大型障碍物) ====================
        #
        # # --- A. 售票处 (Ticket Vending Machines) ---
        # tvm_width, tvm_height = 4, 6
        # tvm_margin_wall = 4
        #
        # for x_pos in [tvm_margin_wall, grid_x - tvm_margin_wall - tvm_width]:
        #     add_obstacle(x_pos, center_y + 4, x_pos + tvm_width, center_y + 4 + tvm_height)
        #     add_obstacle(x_pos, center_y - 10, x_pos + tvm_width, center_y - 4)

        # --- B. 楼梯 (Stairs) ---
        stair_width = 6
        stair_height = 3
        stair_pad_x = 5
        stair_pad_y = 0

        stair_x_positions = [
            paid_x_min + stair_pad_x,
            center_x - stair_width / 2,
            paid_x_max - stair_pad_x - stair_width
        ]
        stair_y_positions = [
            paid_y_min + stair_pad_y,
            paid_y_max - stair_pad_y - stair_height
        ]

        for x in stair_x_positions:
            for y in stair_y_positions:
                add_obstacle(x, y, x + stair_width, y + stair_height)

        # --- C. 客服中心 ---
        service_size = 4
        service_margin = 2
        add_obstacle(center_x - service_size / 2, paid_y_min - service_margin - service_size,
                     center_x + service_size / 2, paid_y_min - service_margin)
        add_obstacle(center_x - service_size / 2, paid_y_max + service_margin,
                     center_x + service_size / 2, paid_y_max + service_margin + service_size)

        # ==================== 4. 闸机与围栏 (Gates) ====================

        gate_len = 2.0
        gate_thick = 0.5

        def create_gate_segment(is_vertical, fixed_axis_pos, start_pos, end_pos, num_gates, wall_limits):
            total_span = end_pos - start_pos
            unit_size = total_span / num_gates

            for i in range(num_gates):
                base = start_pos + i * unit_size
                obs_start = base + (unit_size * 0.2)
                obs_end = obs_start + gate_thick

                if is_vertical:
                    add_obstacle(fixed_axis_pos - gate_len / 2, obs_start, fixed_axis_pos + gate_len / 2, obs_end)
                else:
                    add_obstacle(obs_start, fixed_axis_pos - gate_len / 2, obs_end, fixed_axis_pos + gate_len / 2)

            # 封堵墙
            first_gate_pos = start_pos + (unit_size * 0.2)
            last_gate_pos = start_pos + (num_gates - 1) * unit_size + (unit_size * 0.2) + gate_thick

            if is_vertical:
                self.walls.append(((fixed_axis_pos, wall_limits[0]), (fixed_axis_pos, first_gate_pos)))
                self.walls.append(((fixed_axis_pos, last_gate_pos), (fixed_axis_pos, wall_limits[1])))
            else:
                self.walls.append(((wall_limits[0], fixed_axis_pos), (first_gate_pos, fixed_axis_pos)))
                self.walls.append(((last_gate_pos, fixed_axis_pos), (wall_limits[1], fixed_axis_pos)))

        # --- 闸机配置 ---
        v_gate_margin = (paid_y_max - paid_y_min) * 0.2
        gap = 2
        h_gate_left_start = paid_x_min + stair_pad_x + stair_width + gap
        h_gate_left_end = center_x - stair_width / 2 - gap
        h_gate_right_start = center_x + stair_width / 2 + gap
        h_gate_right_end = paid_x_max - stair_pad_x - stair_width - gap

        gate_configurations = [
            (True, paid_x_min, paid_y_min + v_gate_margin, paid_y_max - v_gate_margin, 5, (paid_y_min, paid_y_max)),
            (True, paid_x_max, paid_y_min + v_gate_margin, paid_y_max - v_gate_margin, 5, (paid_y_min, paid_y_max)),
            (False, paid_y_min, h_gate_left_start, h_gate_left_end, 4, (paid_x_min, center_x - stair_width / 2)),
            (False, paid_y_min, h_gate_right_start, h_gate_right_end, 4, (center_x + stair_width / 2, paid_x_max)),
            (False, paid_y_max, h_gate_left_start, h_gate_left_end, 4, (paid_x_min, center_x - stair_width / 2)),
            (False, paid_y_max, h_gate_right_start, h_gate_right_end, 4, (center_x + stair_width / 2, paid_x_max)),
        ]

        for config in gate_configurations:
            create_gate_segment(*config)

        # 补充墙体
        self.walls.append(((center_x - stair_width / 2, paid_y_min), (center_x + stair_width / 2, paid_y_min)))
        self.walls.append(((center_x - stair_width / 2, paid_y_max), (center_x + stair_width / 2, paid_y_max)))

        # ==================== 5. [全局] 结构柱 (Structural Columns) ====================
        # 注意：结构柱放在最后生成，并增加碰撞检测，防止与现有设施重叠

        column_size = 1.5
        column_offset_y = 3.0
        num_total_columns = 10  # 增加数量以覆盖全图

        # 生成覆盖全图的X坐标 (留出少许边距)
        # 从地图左侧 5% 到 地图右侧 95%
        map_start_x = grid_x * 0.05
        map_end_x = grid_x * 0.95
        column_x_positions = np.linspace(map_start_x, map_end_x, num_total_columns)

        def is_position_clear(cx, cy, size):
            """简单的碰撞检测：检查柱子位置是否与现有障碍物重叠"""
            margin = 0  # 额外安全距离
            c_min_x, c_max_x = cx - size / 2 - margin, cx + size / 2 + margin
            c_min_y, c_max_y = cy - size / 2 - margin, cy + size / 2 + margin

            for obs in self.solid_obstacles:
                # AABB 包围盒重叠检测
                if not (c_max_x < obs['x_min'] or c_min_x > obs['x_max'] or
                        c_max_y < obs['y_min'] or c_min_y > obs['y_max']):
                    return False  # 发生重叠
            return True

        for col_x in column_x_positions:
            # 1. 检测上排柱子位置
            col_y_top = center_y + column_offset_y
            if is_position_clear(col_x, col_y_top, column_size):
                # 额外检查：不要生成在付费区边界墙(闸机线)上
                # 如果距离付费区左右边界太近 (< 1.5)，则跳过
                if abs(col_x - paid_x_min) > 1.5 and abs(col_x - paid_x_max) > 1.5:
                    add_obstacle(col_x - column_size / 2, col_y_top,
                                 col_x + column_size / 2, col_y_top + column_size)

            # 2. 检测下排柱子位置
            col_y_bottom = center_y - column_offset_y - column_size
            if is_position_clear(col_x, col_y_bottom + column_size / 2, column_size):  # center adjustment
                if abs(col_x - paid_x_min) > 1.5 and abs(col_x - paid_x_max) > 1.5:
                    add_obstacle(col_x - column_size / 2, col_y_bottom,
                                 col_x + column_size / 2, col_y_bottom + column_size)

        # ==================== 6. 数据转换 ====================
        self._create_exits()

        self.walls_numpy = []
        for start_pt, end_pt in self.walls:
            self.walls_numpy.append((
                np.array(start_pt, dtype=np.float64),
                np.array(end_pt, dtype=np.float64)
            ))

    def _create_exits(self):
        """在墙壁上创建出口"""
        for exit_pos in self.exits:
            exit_x, exit_y = int(exit_pos[0]), int(exit_pos[1])
            new_walls = []
            for wall_start, wall_end in self.walls:
                if self._point_on_wall_segment((exit_x, exit_y), wall_start, wall_end):
                    gate_width = 1
                    if wall_start[0] == wall_end[0]:  # 垂直墙
                        if exit_y - gate_width // 2 > wall_start[1]:
                            new_walls.append((wall_start, (wall_start[0], exit_y - gate_width // 2)))
                        if exit_y + gate_width // 2 < wall_end[1]:
                            new_walls.append(((wall_end[0], exit_y + gate_width // 2), wall_end))
                    else:  # 水平墙
                        if exit_x - gate_width // 2 > wall_start[0]:
                            new_walls.append((wall_start, (exit_x - gate_width // 2, wall_start[1])))
                        if exit_x + gate_width // 2 < wall_end[0]:
                            new_walls.append(((exit_x + gate_width // 2, wall_end[1]), wall_end))
                else:
                    new_walls.append((wall_start, wall_end))
            self.walls = new_walls

    def _point_on_wall_segment(self, point, wall_start, wall_end):
        px, py = point
        x1, y1 = wall_start
        x2, y2 = wall_end
        if not (min(x1, x2) <= px <= max(x1, x2) and min(y1, y2) <= py <= max(y1, y2)):
            return False
        if x1 == x2:
            return px == x1
        elif y1 == y2:
            return py == y1
        else:
            return abs((py - y1) * (x2 - x1) - (px - x1) * (y2 - y1)) < 1e-6

    def _build_static_geometry(self):
        """
        【统一预处理】同时生成用于"射线检测"和"物理碰撞"的向量化数据
        """
        # ==========================================
        # 1. 准备碰撞检测专用数据 (Collision Data)
        # ==========================================

        # A. 矩形障碍物 (用于快速区域检查)
        if self.solid_obstacles:
            self.obs_rects_array = np.array([
                [obs['x_min'], obs['y_min'], obs['x_max'], obs['y_max']]
                for obs in self.solid_obstacles
            ], dtype=np.float32)
        else:
            self.obs_rects_array = np.zeros((0, 4), dtype=np.float32)

        # B. 独立墙壁 (用于线段距离检查)
        # 注意：这里只存纯墙壁，不存障碍物的边，避免碰撞检测重复计算
        if self.walls:
            # self.walls 格式: [((x1,y1), (x2,y2)), ...]
            walls_arr = np.array(self.walls, dtype=np.float32)
            self.wall_starts_array = walls_arr[:, 0, :]  # (M, 2)
            self.wall_vecs_array = walls_arr[:, 1, :] - walls_arr[:, 0, :]  # (M, 2)
            # 预计算长度平方，避免除零
            self.wall_lens_sq_array = np.sum(self.wall_vecs_array ** 2, axis=1)
            # 防止除零 (虽然墙长度理论上>0)
            self.wall_lens_sq_array[self.wall_lens_sq_array < 1e-10] = 1e-10
        else:
            self.wall_starts_array = np.zeros((0, 2), dtype=np.float32)
            self.wall_vecs_array = np.zeros((0, 2), dtype=np.float32)
            self.wall_lens_sq_array = np.zeros((0,), dtype=np.float32)

        # ==========================================
        # 2. 准备射线检测专用数据 (Raycasting Data)
        # ==========================================
        # 射线检测不管实心空心，只看"线"。所以要把墙壁和障碍物边都合起来。

        all_edges = []

        # 加入纯墙壁
        if len(self.walls) > 0:
            # 复用上面转好的 numpy 数组，不需要 self.walls_numpy 了
            all_edges.append(np.array(self.walls, dtype=np.float32))

        # 加入障碍物的 4 条边
        for rect in self.solid_obstacles:
            x_min, y_min, x_max, y_max = rect['x_min'], rect['y_min'], rect['x_max'], rect['y_max']
            edges = np.array([
                [[x_min, y_min], [x_max, y_min]],  # 底边
                [[x_max, y_min], [x_max, y_max]],  # 右边
                [[x_max, y_max], [x_min, y_max]],  # 顶边
                [[x_min, y_max], [x_min, y_min]]  # 左边
            ], dtype=np.float32)
            all_edges.append(edges)

        # 合并所有线段
        if all_edges:
            self.static_lines = np.vstack(all_edges)  # (Total_Edges, 2, 2)
            self.static_line_starts = self.static_lines[:, 0, :]
            self.static_line_vecs = self.static_lines[:, 1, :] - self.static_lines[:, 0, :]
        else:
            self.static_lines = None
            self.static_line_starts = None
            self.static_line_vecs = None

    def is_valid_position(self, pos):
        """检查位置是否有效（包含墙壁和边界）"""
        x, y = pos
        margin = 0.1
        if (x < margin or x >= self.grid_size_x - margin or
                y < margin or y >= self.grid_size_y - margin):
            return False
        if self._is_wall_collision(pos):
            return False
        return True

    def _is_wall_collision(self, pos, use_safety_margin=True):
        """
        【向量化版本】检查点是否与任何墙壁或障碍物碰撞
        """
        pos = np.array(pos, dtype=np.float32)  # 确保是numpy array
        x, y = pos
        safety_margin = self.AGENT_RADIUS if use_safety_margin else 0

        # ---------------------------------------------------------
        # 1. 矩形障碍物检查 (Vectorized Area Check)
        # ---------------------------------------------------------
        if self.obs_rects_array.shape[0] > 0:
            # 利用广播机制一次性比较：
            # 判断点是否在 [x_min-margin, x_max+margin] 和 [y_min-margin, y_max+margin] 范围内

            # 提取坐标列 (N,)
            x_mins = self.obs_rects_array[:, 0]
            y_mins = self.obs_rects_array[:, 1]
            x_maxs = self.obs_rects_array[:, 2]
            y_maxs = self.obs_rects_array[:, 3]

            # 并行比较
            in_x = (x >= x_mins - safety_margin) & (x <= x_maxs + safety_margin)
            in_y = (y >= y_mins - safety_margin) & (y <= y_maxs + safety_margin)

            # 如果同时满足 x 和 y 范围，说明碰撞
            if np.any(in_x & in_y):
                return True

        # ---------------------------------------------------------
        # 2. 墙壁线段检查 (Vectorized Point-to-Segment Distance)
        # ---------------------------------------------------------
        if self.wall_starts_array.shape[0] > 0:
            # 计算点 P 到所有线段起点的向量 AP = P - A
            # pos (2,) - starts (M, 2) -> ap (M, 2)
            ap = pos - self.wall_starts_array

            # 计算投影比例 t = dot(AP, AB) / dot(AB, AB)
            t_numer = np.sum(ap * self.wall_vecs_array, axis=1)

            # 安全除法：如果墙长为0（退化为点），t设为0
            t = np.divide(t_numer, self.wall_lens_sq_array,
                          out=np.zeros_like(t_numer),
                          where=self.wall_lens_sq_array > 1e-10)

            # 将 t 限制在线段范围内 [0, 1]
            t = np.clip(t, 0.0, 1.0)

            # 计算线段上最近点 C = A + t * AB
            # t[:, np.newaxis] 将 (M,) 变为 (M, 1) 以支持广播
            closest_points = self.wall_starts_array + t[:, np.newaxis] * self.wall_vecs_array

            # 计算距离平方 ||P - C||^2
            dists_sq = np.sum((pos - closest_points) ** 2, axis=1)

            # 检查是否有任何距离小于 safety_margin^2
            # 使用平方比较避免开根号，性能更好
            if np.any(dists_sq < safety_margin ** 2):
                return True

        return False

    def is_at_exit(self, pos):
        for exit_pos in self.exits:
            if np.linalg.norm(pos - exit_pos) <= self.EXIT_RADIUS:
                return True
        return False

    def initialize_positions_configurable(self, agents, zone_config, fire_system,
                                          strict_safe_threshold=0.9, safety_buffer_radius=1.5):
        """
        初始化智能体位置，依赖 FireSystem 进行安全检查
        """
        agent_positions = {}
        used_positions = []
        probabilities = [z['probability'] for z in zone_config]

        for agent in agents:
            if len(zone_config) == 1 and zone_config[0]['probability'] == 1.0:
                zone = zone_config[0]
            else:
                zone = np.random.choice(zone_config, p=probabilities)

            attempts = 0
            max_attempts = 2000

            while attempts < max_attempts:
                x = np.random.uniform(zone['x_range'][0], zone['x_range'][1])
                y = np.random.uniform(zone['y_range'][0], zone['y_range'][1])
                center_pos = np.array([x, y], dtype=np.float32)

                if self.is_valid_position(center_pos):
                    is_neighborhood_safe = True
                    # 检查中心点
                    if fire_system.get_env_factor_at_position(center_pos) < strict_safe_threshold:
                        is_neighborhood_safe = False

                    # 检查周围卫星点
                    if is_neighborhood_safe:
                        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
                        for angle in angles:
                            check_pos = center_pos + np.array([
                                np.cos(angle) * safety_buffer_radius,
                                np.sin(angle) * safety_buffer_radius
                            ])
                            factor = fire_system.get_env_factor_at_position(check_pos)
                            if factor < strict_safe_threshold:
                                is_neighborhood_safe = False
                                break

                    if is_neighborhood_safe:
                        too_close = False
                        for used_pos in used_positions:
                            if np.linalg.norm(center_pos - used_pos) < 1.0:
                                too_close = True
                                break
                        if not too_close:
                            agent_positions[agent] = center_pos
                            used_positions.append(center_pos)
                            break
                attempts += 1

            if attempts >= max_attempts:
                print(f"⚠️ Warning: Could not find STRICT safe position for {agent}.")

        return agent_positions