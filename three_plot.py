# =========================================================================
# 脚本二：6x9网面绑扎效率统计结果分析
# Author: Gemini
# Date: 2025/09/16
#
# 功能: 快速计算三种策略的总成本，生成论文所需的表格和图表
# =========================================================================
import numpy as np
import matplotlib.pyplot as plt
import math
import time

# --- 1. 仿真核心参数 ---
GRID_COLS, GRID_ROWS = 6, 9
TIME_PER_MM = 1.0 / 200.0
TIME_PER_DEG = 1.0 / 90.0
GRID_SPACING = 200.0
INITIAL_POS = np.array([-0.5 * GRID_SPACING, 0.5 * GRID_SPACING])
INITIAL_ANGLE_DEG = 0.0


# --- 2. 辅助函数和算法实现 ---
# (此处的 get_all_tasks, calculate_costs, look_scheduler 函数与前一个统计代码完全相同)
def get_all_tasks():
    tasks = []
    for x in range(GRID_COLS):
        for y in range(GRID_ROWS):
            tasks.append({'id': (x, y, 0), 'pos': np.array([x, y]) * GRID_SPACING})
            tasks.append({'id': (x, y, 1), 'pos': np.array([x + 1, y]) * GRID_SPACING})
            tasks.append({'id': (x, y, 2), 'pos': np.array([x, y + 1]) * GRID_SPACING})
            tasks.append({'id': (x, y, 3), 'pos': np.array([x + 1, y + 1]) * GRID_SPACING})
    return tasks


def calculate_costs(start_pos, end_pos, start_angle_deg, end_angle_deg):
    dist_mm = np.linalg.norm(end_pos - start_pos)
    travel_time = dist_mm * TIME_PER_MM
    angle_diff = (end_angle_deg - start_angle_deg + 180) % 360 - 180
    rotation_time = abs(angle_diff) * TIME_PER_DEG
    return travel_time, rotation_time


def look_scheduler(entry_angle_deg, tasks_in_cell_deg):
    tasks_rad = np.deg2rad(np.array(tasks_in_cell_deg))
    current_angle_rad = np.deg2rad(entry_angle_deg)
    direction = 1
    remaining_tasks = sorted([angle % (2 * math.pi) for angle in tasks_rad])
    current_angle_norm = current_angle_rad % (2 * math.pi)
    ordered_tasks = []
    while remaining_tasks:
        dir_tasks = []
        if direction == 1:
            dir_tasks = [t for t in remaining_tasks if t >= current_angle_norm]
        else:
            dir_tasks = [t for t in remaining_tasks if t <= current_angle_norm];
            dir_tasks.reverse()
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


# --- 3. 三种策略的仿真函数 (无动画) ---
# (此处的三个 simulate_strategy 函数与之前的统计版本完全相同)
def simulate_strategy_A_naive(tasks):
    robot_pos, robot_angle_deg = INITIAL_POS, INITIAL_ANGLE_DEG
    total_travel_time, total_rotation_time = 0, 0
    fixed_corner_angles = [-45, 45, 135, -135]
    cell_path = []
    for x in range(GRID_COLS):
        ys = range(GRID_ROWS) if x % 2 == 0 else reversed(range(GRID_ROWS))
        for y in ys: cell_path.append((x, y))
    for cell_x, cell_y in cell_path:
        cell_center_pos = np.array([cell_x + 0.5, cell_y + 0.5]) * GRID_SPACING
        tt, rt = calculate_costs(robot_pos, cell_center_pos, robot_angle_deg, robot_angle_deg)
        total_travel_time += tt;
        robot_pos = cell_center_pos
        for angle in fixed_corner_angles:
            tt, rt = calculate_costs(robot_pos, robot_pos, robot_angle_deg, angle)
            total_rotation_time += rt;
            robot_angle_deg = angle
    return total_travel_time, total_rotation_time


def simulate_strategy_B_greedy(tasks):
    robot_pos, robot_angle_deg = INITIAL_POS, INITIAL_ANGLE_DEG
    total_travel_time, total_rotation_time = 0, 0
    remaining_tasks = list(tasks)
    while remaining_tasks:
        best_task, min_cost, best_target_angle = None, float('inf'), 0
        for task in remaining_tasks:
            target_pos = task['pos']
            target_angle_deg = math.degrees(math.atan2(target_pos[1] - robot_pos[1], target_pos[0] - robot_pos[0]))
            tt, rt = calculate_costs(robot_pos, target_pos, robot_angle_deg, target_angle_deg)
            if tt + rt < min_cost:
                min_cost, best_task, best_target_angle = tt + rt, task, target_angle_deg
        target_pos = best_task['pos']
        tt, rt = calculate_costs(robot_pos, target_pos, robot_angle_deg, best_target_angle)
        total_travel_time += tt;
        total_rotation_time += rt
        robot_pos, robot_angle_deg = target_pos, best_target_angle
        remaining_tasks.remove(best_task)
    return total_travel_time, total_rotation_time


def simulate_strategy_C_look(tasks):
    robot_pos, robot_angle_deg = INITIAL_POS, INITIAL_ANGLE_DEG
    total_travel_time, total_rotation_time = 0, 0
    base_corner_angles = [-45, 45, 135, -135]
    cell_path = []
    for x in range(GRID_COLS):
        ys = range(GRID_ROWS) if x % 2 == 0 else reversed(range(GRID_ROWS))
        for y in ys: cell_path.append((x, y))
    for cell_x, cell_y in cell_path:
        cell_center_pos = np.array([cell_x + 0.5, cell_y + 0.5]) * GRID_SPACING
        tt, rt = calculate_costs(robot_pos, cell_center_pos, robot_angle_deg, robot_angle_deg)
        total_travel_time += tt;
        robot_pos = cell_center_pos
        entry_angle = robot_angle_deg
        optimized_order = look_scheduler(entry_angle, base_corner_angles)
        for angle in optimized_order:
            tt, rt = calculate_costs(robot_pos, robot_pos, robot_angle_deg, angle)
            total_rotation_time += rt;
            robot_angle_deg = angle
    return total_travel_time, total_rotation_time


# --- 4. 运行仿真并分析结果 ---
if __name__ == "__main__":
    all_tasks = get_all_tasks()
    print("正在进行 6x9 网格仿真计算，请稍候...")

    start_time = time.time();
    tt_a, rt_a = simulate_strategy_A_naive(all_tasks);
    total_a = tt_a + rt_a;
    print(f"策略A 计算完成, 耗时: {time.time() - start_time:.2f}s")
    start_time = time.time();
    tt_b, rt_b = simulate_strategy_B_greedy(all_tasks.copy());
    total_b = tt_b + rt_b;
    print(f"策略B 计算完成, 耗时: {time.time() - start_time:.2f}s")
    start_time = time.time();
    tt_c, rt_c = simulate_strategy_C_look(all_tasks);
    total_c = tt_c + rt_c;
    print(f"策略C 计算完成, 耗时: {time.time() - start_time:.2f}s")

    print("\n" + "=" * 50);
    print("            6x9 网格仿真结果对比分析 (单位: 秒)            ");
    print("=" * 50)
    print(f"{'策略':<22} {'移动耗时':>10} {'旋转耗时':>10} {'总耗时':>10}")
    print("-" * 50)
    print(f"{'策略A: 固定路径+固定顺序':<22} {tt_a:10.2f} {rt_a:10.2f} {total_a:10.2f}")
    print(f"{'策略B: 全局贪心算法':<22} {tt_b:10.2f} {rt_b:10.2f} {total_b:10.2f}")
    print(f"{'策略C: 固定路径+LOOK优化':<22} {tt_c:10.2f} {rt_c:10.2f} {total_c:10.2f}")
    print("=" * 50)
    print(f"相比策略A，LOOK算法优化策略总耗时减少: {(total_a - total_c) / total_a * 100:.2f}%")
    print(f"相比策略B，LOOK算法优化策略总耗时减少: {(total_b - total_c) / total_b * 100:.2f}%")

    plt.style.use('seaborn-v0_8-whitegrid')
    labels = ['策略A\n(固定路径\n+固定顺序)', '策略B\n(全局贪心)', '策略C\n(固定路径\n+LOOK优化)']
    travel_times, rotation_times = [tt_a, tt_b, tt_c], [rt_a, rt_b, rt_c]
    fig, ax = plt.subplots(figsize=(10, 7))
    p1 = ax.bar(labels, travel_times, 0.5, label='移动耗时 (s)')
    p2 = ax.bar(labels, rotation_times, 0.5, bottom=travel_times, label='旋转耗时 (s)')
    ax.set_ylabel('总耗时 (秒)');
    ax.set_title(f'{GRID_COLS}x{GRID_ROWS} 网面绑扎任务效率对比分析', fontsize=16);
    ax.legend()
    for i, (tt, rt) in enumerate(zip(travel_times, rotation_times)):
        ax.text(i, tt + rt + 5, f'{(tt + rt):.1f}s', ha='center', fontsize=12, fontweight='bold')
    plt.tight_layout();
    plt.show()