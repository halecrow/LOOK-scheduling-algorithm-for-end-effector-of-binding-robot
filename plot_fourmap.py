# =========================================================================
# 脚本：四地图双策略效率对比统计分析 (大字号版)
# Author: Gemini
# Date: 2025/09/16
#
# 功能:
# 1. 定义四张不同特征的地图（稀疏、聚集、密集、边缘）。
# 2. 在每张地图上运行两种策略，计算总旋转角度。
# 3. 生成最终的对比数据表格和四分组柱状图（字体已放大）。
# =========================================================================
import numpy as np
import matplotlib.pyplot as plt
import math
import time

# --- 【新增】全局字体大小配置 ---
plt.rcParams.update({
    'font.size': 18,  # 默认字体大小
    'axes.titlesize': 24,  # 坐标轴标题
    'axes.labelsize': 20,  # X和Y轴标签
    'xtick.labelsize': 16,  # X轴刻度
    'ytick.labelsize': 16,  # Y轴刻度
    'legend.fontsize': 16,  # 图例
})

# --- 1. 仿真核心参数 ---
GRID_COLS, GRID_ROWS = 5, 5
GRID_SPACING = 200.0
INITIAL_ANGLE_DEG = 0.0

# --- 2. 定义四张不同的地图 ---
MAP_CONFIGS = {
    "Map 1: Sparse": {
        (1, 0), (2, 4), (5, 4), (4, 1),
    },
    "Map 2: Clustered": {
        # 在左上角区域密集分布
        (0, 4), (1, 4), (0, 5), (1, 5),
        (0, 2), (1, 2), (0, 3), (1, 3),
        (2, 4), (3, 4),
    },
    "Map 3: Dense": {
        (1, 0), (1, 2), (2, 4), (5, 4), (0, 4), (3, 2),
        (4, 1), (4, 5), (3, 0), (0, 0), (5, 0), (4, 3),
        (2, 3), (3, 4), (1, 4),
    },
    "Map 4: Edge Points": {
        # 点位主要分布在S形路径的边缘和拐角处
        (0, 0), (1, 0),
        (0, 4), (1, 4), (0, 5),
        (2, 4), (3, 4), (2, 5),
        (2, 0), (3, 0),
        (4, 0), (5, 0), (4, 1),
        (4, 4), (5, 4), (4, 5)
    }
}


# --- 3. 辅助计算与绘图函数 ---
def get_tasks_on_path(path, pre_completed_coords):
    tasks = []
    for node in path:
        x, y = node['cell_id']
        corners = {
            (x, y): {'id': (x, y, 0), 'angle': -135}, (x + 1, y): {'id': (x, y, 1), 'angle': -45},
            (x, y + 1): {'id': (x, y, 2), 'angle': 135}, (x + 1, y + 1): {'id': (x, y, 3), 'angle': 45}
        }
        for coord, task_info in corners.items():
            tasks.append({'id': task_info['id'], 'pos': np.array(coord) * GRID_SPACING, 'angle': task_info['angle'],
                          'is_completed': coord in pre_completed_coords})
    return tasks


def generate_s_path(cols, rows):
    path = []
    y_indices = range(0, rows, 2)
    x_indices = range(0, cols, 2)
    for i, x in enumerate(x_indices):
        current_y_indices = y_indices if i % 2 == 0 else reversed(y_indices)
        for y in current_y_indices:
            path.append({'cell_id': (x, y)})
    return path


def look_scheduler(entry_angle_deg, tasks_in_cell_deg):
    tasks_rad, current_angle_rad = np.deg2rad(np.array(tasks_in_cell_deg)), np.deg2rad(entry_angle_deg)
    direction, ordered_tasks = 1, []
    remaining_tasks = sorted([angle % (2 * math.pi) for angle in tasks_rad])
    current_angle_norm = current_angle_rad % (2 * math.pi)
    while remaining_tasks:
        dir_tasks = []
        if direction == 1:
            dir_tasks = [t for t in remaining_tasks if t >= current_angle_norm]
        else:
            dir_tasks = [t for t in remaining_tasks if t <= current_angle_norm]; dir_tasks.reverse()
        if not dir_tasks:
            direction *= -1
            if direction == 1:
                dir_tasks = sorted([t for t in remaining_tasks])
            else:
                dir_tasks = sorted([t for t in remaining_tasks], reverse=True)
        next_task = dir_tasks[0]
        ordered_tasks.append(np.rad2deg(next_task))
        remaining_tasks.remove(next_task)
        current_angle_norm = next_task
    return ordered_tasks


def plot_map_layout(map_name, tasks, path):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':')
    ax.set_title(f"Layout for {map_name}")  # 字号由全局控制
    ax.set_xlabel("X-Coordinate (mm)")
    ax.set_ylabel("Y-Coordinate (mm)")
    ax.set_xlim(-GRID_SPACING, (GRID_COLS + 1) * GRID_SPACING)
    ax.set_ylim(-GRID_SPACING, (GRID_ROWS + 1) * GRID_SPACING)

    path_points = np.array([node['pos'] for node in path]) * GRID_SPACING
    ax.plot(path_points[:, 0], path_points[:, 1], 'r--', alpha=0.5, label='Planned Path')

    to_do_pos = np.array([t['pos'] for t in tasks if not t['is_completed']])
    pre_com_pos = np.array([t['pos'] for t in tasks if t['is_completed']])

    if to_do_pos.size > 0: ax.plot(to_do_pos[:, 0], to_do_pos[:, 1], 'ro', markersize=8, label='To-Do')
    if pre_com_pos.size > 0: ax.plot(pre_com_pos[:, 0], pre_com_pos[:, 1], 'yo', markersize=8,
                                     label='Pre-Completed (Skipped)')

    ax.legend(loc='upper right')
    return fig


# --- 4. 核心计算函数 ---
def calculate_rotation_for_strategy(strategy_name, all_tasks, planned_path):
    robot_angle_deg = INITIAL_ANGLE_DEG
    total_rotation = 0

    for node in planned_path:
        start_angle_for_cell = 0.0
        if strategy_name == "Strategy 2: LOOK Continuous Optimization":
            start_angle_for_cell = robot_angle_deg
        else:
            angle_diff = (0.0 - robot_angle_deg + 180) % 360 - 180
            total_rotation += abs(angle_diff)
            robot_angle_deg = 0.0

        cell_id = node['cell_id']
        tasks_in_cell = [t for t in all_tasks if t['id'][0] == cell_id[0] and t['id'][1] == cell_id[1]]
        angles_to_do = [t['angle'] for t in tasks_in_cell if not t['is_completed']]

        if angles_to_do:
            tying_order = []
            if strategy_name == "Strategy 2: LOOK Continuous Optimization":
                tying_order = look_scheduler(start_angle_for_cell, angles_to_do)
            else:
                tying_order = sorted([a for a in angles_to_do if a >= 0]) + sorted([a for a in angles_to_do if a < 0])

            current_angle = start_angle_for_cell
            for angle in tying_order:
                angle_diff = (angle - current_angle + 180) % 360 - 180
                total_rotation += abs(angle_diff)
                current_angle = angle
            robot_angle_deg = current_angle

        if strategy_name == "Strategy 1: Reset to Zero":
            angle_diff = (0.0 - robot_angle_deg + 180) % 360 - 180
            total_rotation += abs(angle_diff)
            robot_angle_deg = 0.0

    return total_rotation


# --- 5. 主程序 ---
if __name__ == "__main__":
    s_path_cells = generate_s_path(GRID_COLS, GRID_ROWS)
    results = {}

    print("Generating map layouts and running simulations...")
    start_time = time.time()

    map_figures = []
    for map_name, coords in MAP_CONFIGS.items():
        print(f"  - Processing {map_name}...")
        tasks = get_tasks_on_path(s_path_cells, coords)

        s_path_coords = []
        for node in s_path_cells:
            x, y = node['cell_id']
            s_path_coords.append({'pos': np.array([x + 0.5, y + 0.5])})
        fig = plot_map_layout(map_name, tasks, s_path_coords)
        map_figures.append(fig)

        rot1 = calculate_rotation_for_strategy("Strategy 1: Reset to Zero", tasks, s_path_cells)
        rot2 = calculate_rotation_for_strategy("Strategy 2: LOOK Continuous Optimization", tasks, s_path_cells)

        results[map_name] = {
            "Strategy 1": rot1,
            "Strategy 2": rot2,
            "Improvement (%)": (rot1 - rot2) / rot1 * 100 if rot1 > 0 else 0
        }
    print(f"All simulations completed in {time.time() - start_time:.2f}s")

    # --- 6. 结果展示 ---
    print("\n" + "=" * 80);
    print(" " * 20 + "Simulation Results Comparison");
    print("=" * 80)
    print(f"{'Map Name':<25} | {'Strategy 1 (Reset)':>20} | {'Strategy 2 (LOOK Opt.)':>22} | {'Improvement (%)':>15}")
    print("-" * 80)
    for map_name, data in results.items():
        print(
            f"{map_name:<25} | {data['Strategy 1']:>20.1f}° | {data['Strategy 2']:>22.1f}° | {data['Improvement (%)']:>14.2f}%")
    print("=" * 80)

    # 绘制最终的统计对比图
    plt.style.use('seaborn-v0_8-whitegrid')
    map_labels = [name.replace(": ", ":\n") for name in results.keys()]
    strat1_values = [d['Strategy 1'] for d in results.values()]
    strat2_values = [d['Strategy 2'] for d in results.values()]

    x = np.arange(len(map_labels))
    width = 0.35

    fig_results, ax_results = plt.subplots(figsize=(14, 8))
    rects1 = ax_results.bar(x - width / 2, strat1_values, width, label='Strategy 1: Reset to Zero', color='indianred')
    rects2 = ax_results.bar(x + width / 2, strat2_values, width, label='Strategy 2: LOOK Continuous Optimization',
                            color='cornflowerblue')

    ax_results.set_ylabel('Total Rotation Angle (°)')  # 字号由全局控制
    ax_results.set_title('Strategy Performance Comparison Across Different Maps')  # 字号由全局控制
    ax_results.set_xticks(x)
    ax_results.set_xticklabels(map_labels, rotation=0, ha='center')
    ax_results.legend()

    # 【修改】为柱状图标签也指定更大的字号
    ax_results.bar_label(rects1, padding=3, fmt='%.0f', fontsize=14)
    ax_results.bar_label(rects2, padding=3, fmt='%.0f', fontsize=14)

    fig_results.tight_layout()
    plt.show()