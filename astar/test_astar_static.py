import numpy as np
import matplotlib.pyplot as plt

from envs.components.building import BuildingManager


from astar_planner import AStarPlanner


def main():
    # ==========================================
    # 2. 初始化环境
    # ==========================================
    # 定义地图大小 (根据你的 subway 场景逻辑)
    MAP_WIDTH = 80
    MAP_HEIGHT = 40

    print("Initializing BuildingManager...")
    # 你的 BuildingManager 会自动调用 _generate_building_structure_subway
    bm = BuildingManager(grid_size_x=MAP_WIDTH, grid_size_y=MAP_HEIGHT)

    # 打印一下加载了多少障碍物，确认初始化成功
    print(f"Loaded: {len(bm.solid_obstacles)} solid obstacles, {len(bm.walls)} wall segments.")

    # ==========================================
    # 3. 初始化 A* 规划器
    # ==========================================
    # 只需传入 bm 实例，它会自动读取尺寸和障碍物
    planner = AStarPlanner(bm, resolution=0.25)

    # ==========================================
    # 4. 运行路径规划
    # ==========================================
    # 选择两个点进行测试
    # 起点：在中心左侧某处
    start_pos = [35.0, 20.0]
    # 终点：右上角的出口附近 (你的代码里出口在 grid_x-margin, grid_y-margin)
    end_pos = [78.0, 38.0]

    print(f"Planning from {start_pos} to {end_pos}...")
    path = planner.plan(start_pos, end_pos)

    # ==========================================
    # 5. 可视化结果
    # ==========================================
    plt.figure(figsize=(12, 6))

    # --- A. 画 A* 计算出的栅格地图 (背景) ---
    # 转置 (.T) 是为了对应 matplotlib 的坐标系 (x横y纵)
    plt.imshow(planner.grid_map.T, origin='lower', cmap='Greys',
               extent=[0, MAP_WIDTH, 0, MAP_HEIGHT])

    # --- B. 画 真实的矢量障碍物 (红色线框) 用于对比 ---
    # 画矩形障碍物
    for rect_data in bm.solid_obstacles:
        r = [rect_data['x_min'], rect_data['y_min'], rect_data['x_max'], rect_data['y_max']]
        rect = plt.Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1],
                             linewidth=1, edgecolor='red', facecolor='none', alpha=0.8, label='Obstacle')
        plt.gca().add_patch(rect)

    # 画墙壁/闸机线
    # 你的 walls 列表格式是 [((x1,y1), (x2,y2)), ...]
    for wall_seg in bm.walls:
        p1, p2 = wall_seg
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', linewidth=1, alpha=0.5, label='Wall')

    # --- C. 画 规划出的路径 (绿色) ---
    if path is not None:
        plt.plot(path[:, 0], path[:, 1], 'g-', linewidth=2.5, label='A* Path')
        plt.scatter(start_pos[0], start_pos[1], c='lime', s=100, edgecolors='black', zorder=5, label='Start')
        plt.scatter(end_pos[0], end_pos[1], c='blue', s=100, edgecolors='black', zorder=5, label='End')
    else:
        plt.scatter(start_pos[0], start_pos[1], c='red', marker='x', s=100, label='Start (Blocked?)')

    # 去除重复图例
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='lower right')

    plt.title("A* Path Planning on BuildingManager Map")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.xlim(0, MAP_WIDTH)
    plt.ylim(0, MAP_HEIGHT)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()