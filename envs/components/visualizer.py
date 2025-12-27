import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


class Visualizer:
    def __init__(self, grid_size_x, grid_size_y, render_mode):
        self.grid_size_x = grid_size_x
        self.grid_size_y = grid_size_y
        self.render_mode = render_mode
        self.fig = None
        self.ax = None
        self.colorbar = None

        plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']

    def render(self, agent_positions, agent_paths, exits, fire_system, building_manager, current_step):
        if self.render_mode is None: return

        if self.fig is None:
            aspect_ratio = self.grid_size_y / self.grid_size_x
            fig_width = 12
            fig_height = fig_width * aspect_ratio
            self.fig, self.ax = plt.subplots(figsize=(fig_width, fig_height))

        self.ax.clear()

        # 1. 绘制环境因子热图
        self._draw_env_factor_heatmap(fire_system)

        # 2. 绘制建筑结构
        self._draw_building_structure(building_manager)

        # 3. 绘制智能体
        colors = ['green', 'purple', 'orange', 'cyan', 'magenta', 'brown', 'pink', 'gray']
        agents = list(agent_positions.keys())  # 假设顺序一致
        for i, agent in enumerate(agents):
            color = colors[i % len(colors)]

            # Path
            if agent in agent_paths and len(agent_paths[agent]) > 1:
                path_array = np.array(agent_paths[agent])
                self.ax.plot(path_array[:, 0], path_array[:, 1], color=color, linewidth=2, alpha=0.7)

            # Position
            pos = agent_positions[agent]
            self.ax.scatter(pos[0], pos[1], c=color, s=50, marker='o', edgecolors='black', label=agent, zorder=20)

        # 4. 绘制出口
        for i, exit_pos in enumerate(exits):
            self.ax.scatter(exit_pos[0], exit_pos[1], c='blue', s=200, marker='s', edgecolors='white', zorder=15)

        # Settings
        self.ax.set_xlim(0, self.grid_size_x)
        self.ax.set_ylim(0, self.grid_size_y)
        self.ax.set_aspect('equal')
        self.ax.set_title(f'Env Factor Evacuation - Step: {current_step}')
        self.ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        if self.render_mode == "human":
            plt.pause(0.01)
        elif self.render_mode == "rgb_array":
            self.fig.canvas.draw()
            buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(self.fig.canvas.get_width_height()[::-1] + (3,))
            return buf

    def _draw_env_factor_heatmap(self, fire_system):
        data = fire_system.high_res_env_factor_map
        if data is None: return

        colors = ['darkred', 'red', 'orange', 'yellow', 'white']
        cmap = LinearSegmentedColormap.from_list('fire', colors, N=256)

        im = self.ax.imshow(data, origin='lower', cmap=cmap,
                            extent=[0, self.grid_size_x, 0, self.grid_size_y],
                            aspect='equal', vmin=0, vmax=1, alpha=0.8, zorder=0)

        if self.colorbar is None:
            self.colorbar = plt.colorbar(im, ax=self.ax, shrink=0.6)
            self.colorbar.set_label('Env Factor', rotation=270, labelpad=15)

    def _draw_building_structure(self, building_manager):
        for obs in building_manager.solid_obstacles:
            rect = Rectangle((obs['x_min'], obs['y_min']),
                             obs['x_max'] - obs['x_min'],
                             obs['y_max'] - obs['y_min'],
                             facecolor='#4A4A4A', edgecolor='black', linewidth=2, alpha=0.85, zorder=2)
            self.ax.add_patch(rect)

        for wall_start, wall_end in building_manager.walls:
            self.ax.plot([wall_start[0], wall_end[0]], [wall_start[1], wall_end[1]],
                         color='#2C3E50', linewidth=6, solid_capstyle='round', alpha=0.95, zorder=3)

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)