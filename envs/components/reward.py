import numpy as np


class RewardCalculator:
    def __init__(self, reward_weights, target_reward, max_speed, hazard_radius, critic_radius, max_ray_distance, exits,
                 raycast_num_directions):
        self.reward_weights = reward_weights
        self.target_reward = target_reward
        self.max_speed = max_speed
        self.HAZARD_RADIUS = hazard_radius
        self.CRITIC_RADIUS = critic_radius
        self.max_ray_distance = max_ray_distance
        self.exits = exits
        self.raycast_num_directions = raycast_num_directions

        self.AGENT_RADIUS = 0.3  # 需与Building一致

    def calculate_reward_smooth(self, agent, pos, distance_change, collision, entered_forbidden,
                                fire_dists, wall_dists, velocity_vector, fire_system, building_manager):
        """主奖励函数"""
        # 1. 终点奖励
        exit_reward = self.target_reward if building_manager.is_at_exit(pos) else 0.0

        # 2. 状态判定
        min_fire_dist = self.max_ray_distance
        if fire_dists is not None:
            min_fire_dist = np.min(fire_dists) * self.max_ray_distance

        nearest_exit = min(self.exits, key=lambda e: np.linalg.norm(pos - e))
        dist_to_exit = np.linalg.norm(pos - nearest_exit)

        EXIT_OVERRIDE_DIST = 3.0
        CRITICAL_RADIUS = self.CRITIC_RADIUS
        HAZARD_RADIUS = self.HAZARD_RADIUS

        trust_factor = 1.0
        open_space_weight = 0.0
        proximity_intensity = 0.0

        if dist_to_exit < EXIT_OVERRIDE_DIST:
            pass  # 默认全速冲刺
        elif min_fire_dist < CRITICAL_RADIUS:
            trust_factor = 0.0
            open_space_weight = 1.0
            proximity_intensity = 1.0
        elif min_fire_dist < HAZARD_RADIUS:
            valid_range = HAZARD_RADIUS - CRITICAL_RADIUS
            alpha = (min_fire_dist - CRITICAL_RADIUS) / valid_range
            alpha = np.clip(alpha, 0.0, 1.0)
            trust_factor = alpha
            open_space_weight = 1.0 - alpha
            proximity_intensity = 1.0 - alpha

        # 3. 移动奖励
        raw_movement_reward = (distance_change / (self.max_speed * np.sqrt(2))) * self.reward_weights['movement']
        movement_reward = raw_movement_reward * trust_factor

        # 4. 压迫惩罚
        PROXIMITY_WEIGHT = 2.0
        fire_proximity_penalty = -proximity_intensity * PROXIMITY_WEIGHT

        # 5. 空旷引导
        open_space_reward = 0.0
        if open_space_weight > 0.01:
            raw_open_space = self._calculate_guided_open_space_reward(pos, velocity_vector, fire_dists, wall_dists)
            open_space_reward = raw_open_space * self.reward_weights['open'] * open_space_weight

        # 6. 其他
        time_penalty = -0.5 * self.reward_weights['time']

        env_factor = fire_system.get_env_factor_at_position(pos)
        temp_danger = np.log(1.0 / (env_factor + 1e-6))
        env_penalty = -temp_danger * self.reward_weights['environment']

        wall_penalty = self._calculate_wall_soft_penalty(wall_dists)
        hard_collision = -10.0 if collision else 0.0
        collision_penalty = wall_penalty + hard_collision
        forbidden_penalty = -20.0 if entered_forbidden else 0.0

        total_reward = (exit_reward + movement_reward + time_penalty +
                        collision_penalty + forbidden_penalty + fire_proximity_penalty +
                        env_penalty + open_space_reward)  # smoothness 在外部计算
        # print(f'min_fire_dist:{min_fire_dist}')
        # print(f'exit_reward: {exit_reward} | movement_reward: {movement_reward:.2f} | wall_penalty:{wall_penalty}'
        #       f' open_space_reward: {open_space_reward:.2f}|fire_proximity_penalty: {fire_proximity_penalty} |total_reward: {total_reward:.2f}')
        return total_reward

    def calculate_smoothness_penalty(self, path_history, current_pos):
        if len(path_history) < 2: return 0.0
        p_prev_2 = path_history[-2]
        p_prev_1 = path_history[-1]
        p_curr = current_pos
        v_last = p_prev_1 - p_prev_2
        v_curr = p_curr - p_prev_1
        diff_norm = np.linalg.norm(v_curr - v_last)
        return -diff_norm * 1.0 * self.reward_weights['smoothness']

    def _calculate_wall_soft_penalty(self, wall_dists):
        if wall_dists is None: return 0.0
        min_dist = np.min(wall_dists) * self.max_ray_distance
        surface_dist = max(0.0, min_dist - self.AGENT_RADIUS)
        # d_m为警戒半径
        d_m = 1.0
        r_obstacle = -1.0
        if surface_dist < d_m:
            return r_obstacle * (d_m - surface_dist)
        return 0.0

    def _calculate_guided_open_space_reward(self, current_pos, velocity_vec, fire_dists, wall_dists):
        speed = np.linalg.norm(velocity_vec)
        if speed <= 1e-4: return 0.0
        current_move_dir = velocity_vec / speed

        final_dists = np.minimum(fire_dists, wall_dists)

        angles = np.linspace(0, 2 * np.pi, self.raycast_num_directions, endpoint=False)
        ray_dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        nearest_exit = min(self.exits, key=lambda e: np.linalg.norm(current_pos - e))
        to_exit_vec = nearest_exit - current_pos
        dist_to_exit = np.linalg.norm(to_exit_vec)
        if dist_to_exit < 1e-5: return 0.0
        to_exit_dir = to_exit_vec / dist_to_exit

        alignments = np.dot(ray_dirs, to_exit_dir)
        normalized_align = (alignments + 1.0) / 2.0
        lambda_weight = 0.5
        dir_factor = (1.0 - lambda_weight) + lambda_weight * normalized_align

        scores = final_dists * dir_factor
        best_idx = np.argmax(scores)
        best_dir = ray_dirs[best_idx]

        match_score = np.dot(current_move_dir, best_dir)
        return max(0.0, match_score)