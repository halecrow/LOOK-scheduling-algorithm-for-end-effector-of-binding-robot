# =========================================================================
# 6x9钢筋网面绑扎效率对比仿真 (论文实验版)
# Author: Gemini
# Date: 2025/09/16
#
# 核心功能:
# 1. 在6x9网面上对比三种绑扎策略的宏观效率。
# 2. 输出详细的统计数据和对比图表，为论文提供数据支持。
# =========================================================================
import numpy as np
import matplotlib.pyplot as plt
import math
import time

# --- 1. 仿真核心参数 ---

# 环境参数
GRID_COLS = 6  # 6列
GRID_ROWS = 9  # 9行

# 物理和时间成本模型
# 假设机器人移动速度为 200 mm/s, 旋转速度为 90 °/s
# 这使得时间和成本可以互换
TIME_PER_MM = 1.0 / 200.0  # 移动每毫米所需时间 (s)
TIME_PER_DEG = 1.0 / 90.0  # 旋转每度所需时间 (s)
GRID_SPACING = 200.0  # 钢筋间距 (mm)

# 机器人初始状态
INITIAL_POS = np.array([-0.5 * GRID_SPACING, 0.5 * GRID_SPACING])  # 从网格左侧外部开始
INITIAL_ANGLE_DEG = 0.0  # 初始朝向右侧


# --- 2. 辅助函数和算法实现 ---

def get_all_tasks():
    """生成所有6x9=54个单元格的216个待绑扎角点坐标"""
    tasks = []
    for x in range(GRID_COLS):
        for y in range(GRID_ROWS):
            # 单元格中心 (x+0.5, y+0.5)
            # 四个角点 (x,y), (x+1,y), (x,y+1), (x+1,y+1)
            tasks.append({'id': (x, y, 0), 'pos': np.array([x, y]) * GRID_SPACING})
            tasks.append({'id': (x, y, 1), 'pos': np.array([x + 1, y]) * GRID_SPACING})
            tasks.append({'id': (x, y, 2), 'pos': np.array([x, y + 1]) * GRID_SPACING})
            tasks.append({'id': (x, y, 3), 'pos': np.array([x + 1, y + 1]) * GRID_SPACING})
    return tasks


def calculate_costs(start_pos, end_pos, start_angle_deg, end_angle_deg):
    """计算从一个状态到下一个状态的移动和旋转时间成本"""
    dist_mm = np.linalg.norm(end_pos - start_pos)
    travel_time = dist_mm * TIME_PER_MM

    angle_diff = (end_angle_deg - start_angle_deg + 180) % 360 - 180
    rotation_time = abs(angle_diff) * TIME_PER_DEG

    return travel_time, rotation_time


def look_scheduler(entry_angle_deg, tasks_in_cell_deg):
    """
    对单个单元格内的4个任务应用LOOK算法
    返回一个优化后的任务顺序列表
    """
    tasks_rad = np.deg2rad(np.array(tasks_in_cell_deg))
    current_angle_rad = np.deg2rad(entry_angle_deg)

    # 假设初始方向为顺时针 (角度增加)
    direction = 1

    # 归一化所有角度到 [0, 2pi)
    remaining_tasks = sorted([angle % (2 * math.pi) for angle in tasks_rad])
    current_angle_norm = current_angle_rad % (2 * math.pi)

    ordered_tasks = []

    while remaining_tasks:
        # 寻找当前方向上的任务
        dir_tasks = []
        if direction == 1:  # 顺时针
            dir_tasks = [t for t in remaining_tasks if t >= current_angle_norm]
        else:  # 逆时针
            dir_tasks = [t for t in remaining_tasks if t <= current_angle_norm]
            dir_tasks.reverse()  # 逆时针时，从大到小处理

        # 如果当前方向没有任务，则反转方向
        if not dir_tasks:
            direction *= -1
            if direction == 1:
                dir_tasks = sorted([t for t in remaining_tasks])
            else:
                dir_tasks = sorted([t for t in remaining_tasks], reverse=True)

        # 执行找到的任务
        next_task = dir_tasks[0]
        ordered_tasks.append(np.rad2deg(next_task))
        remaining_tasks.remove(next_task)
        current_angle_norm = next_task

    return ordered_tasks


# --- 3. 三种策略的仿真函数 ---

def simulate_strategy_A_naive(tasks):
    """策略一：固定S形路径 + 单元格内固定顺序"""
    robot_pos, robot_angle_deg = INITIAL_POS, INITIAL_ANGLE_DEG
    total_travel_time, total_rotation_time = 0, 0

    # 定义单元格内的固定绑扎顺序 (右下 -> 右上 -> 左上 -> 左下)
    # 假设机器人位于单元格中心
    fixed_corner_angles = [-45, 45, 135, -135]

    # 生成S形单元格访问路径
    cell_path = []
    for x in range(GRID_COLS):
        if x % 2 == 0:  # 偶数列，从下往上
            for y in range(GRID_ROWS):
                cell_path.append((x, y))
        else:  # 奇数列，从上往下
            for y in reversed(range(GRID_ROWS)):
                cell_path.append((x, y))

    for cell_x, cell_y in cell_path:
        cell_center_pos = np.array([cell_x + 0.5, cell_y + 0.5]) * GRID_SPACING

        # 1. 移动到单元格中心
        tt, rt = calculate_costs(robot_pos, cell_center_pos, robot_angle_deg, robot_angle_deg)
        total_travel_time += tt
        robot_pos = cell_center_pos

        # 2. 在单元格内按固定顺序绑扎
        for angle in fixed_corner_angles:
            # 机器人朝向目标角度
            tt, rt = calculate_costs(robot_pos, robot_pos, robot_angle_deg, angle)
            total_rotation_time += rt
            robot_angle_deg = angle
            # (此处省略实际绑扎动作时间)

    return total_travel_time, total_rotation_time


def simulate_strategy_B_greedy(tasks):
    """策略二：全局最近邻贪心算法"""
    robot_pos, robot_angle_deg = INITIAL_POS, INITIAL_ANGLE_DEG
    total_travel_time, total_rotation_time = 0, 0

    remaining_tasks = list(tasks)

    while remaining_tasks:
        best_task = None
        min_cost = float('inf')

        # 寻找下一个成本最低的任务
        for task in remaining_tasks:
            target_pos = task['pos']
            # 从当前位置指向目标点的角度
            target_angle_deg = math.degrees(math.atan2(target_pos[1] - robot_pos[1], target_pos[0] - robot_pos[0]))

            tt, rt = calculate_costs(robot_pos, target_pos, robot_angle_deg, target_angle_deg)
            current_cost = tt + rt

            if current_cost < min_cost:
                min_cost = current_cost
                best_task = task
                best_target_angle = target_angle_deg

        # 移动到最优任务点并更新状态
        target_pos = best_task['pos']
        tt, rt = calculate_costs(robot_pos, target_pos, robot_angle_deg, best_target_angle)
        total_travel_time += tt
        total_rotation_time += rt
        robot_pos, robot_angle_deg = target_pos, best_target_angle

        remaining_tasks.remove(best_task)

    return total_travel_time, total_rotation_time


def simulate_strategy_C_look(tasks):
    """策略三：固定S形路径 + 单元格内LOOK算法优化"""
    robot_pos, robot_angle_deg = INITIAL_POS, INITIAL_ANGLE_DEG
    total_travel_time, total_rotation_time = 0, 0

    # 单元格内的目标角度 (与策略A相同)
    base_corner_angles = [-45, 45, 135, -135]

    # 生成S形单元格访问路径 (与策略A相同)
    cell_path = []
    for x in range(GRID_COLS):
        if x % 2 == 0:
            for y in range(GRID_ROWS):
                cell_path.append((x, y))
        else:
            for y in reversed(range(GRID_ROWS)):
                cell_path.append((x, y))

    for cell_x, cell_y in cell_path:
        cell_center_pos = np.array([cell_x + 0.5, cell_y + 0.5]) * GRID_SPACING

        # 1. 移动到单元格中心
        tt, rt = calculate_costs(robot_pos, cell_center_pos, robot_angle_deg, robot_angle_deg)
        total_travel_time += tt
        robot_pos = cell_center_pos

        # 2. 【核心】使用LOOK算法规划单元格内的绑扎顺序
        # 机器人进入单元格时的朝向即为LOOK算法的初始角度
        entry_angle = robot_angle_deg
        optimized_order = look_scheduler(entry_angle, base_corner_angles)

        for angle in optimized_order:
            tt, rt = calculate_costs(robot_pos, robot_pos, robot_angle_deg, angle)
            total_rotation_time += rt
            robot_angle_deg = angle

    return total_travel_time, total_rotation_time


# --- 4. 运行仿真并分析结果 ---
if __name__ == "__main__":
    all_tasks = get_all_tasks()

    print("正在进行仿真计算，请稍候...")

    # 运行策略A
    start_time = time.time()
    tt_a, rt_a = simulate_strategy_A_naive(all_tasks)
    total_a = tt_a + rt_a
    print(f"策略A (固定路径+固定顺序) 计算完成, 耗时: {time.time() - start_time:.2f}s")

    # 运行策略B
    start_time = time.time()
    tt_b, rt_b = simulate_strategy_B_greedy(all_tasks.copy())
    total_b = tt_b + rt_b
    print(f"策略B (全局贪心) 计算完成, 耗时: {time.time() - start_time:.2f}s")

    # 运行策略C
    start_time = time.time()
    tt_c, rt_c = simulate_strategy_C_look(all_tasks)
    total_c = tt_c + rt_c
    print(f"策略C (固定路径+LOOK优化) 计算完成, 耗时: {time.time() - start_time:.2f}s")

    # --- 5. 结果展示 ---

    # 表格形式
    print("\n" + "=" * 50)
    print("            仿真结果对比分析 (单位: 秒)            ")
    print("=" * 50)
    print(f"{'策略':<22} {'移动耗时':>10} {'旋转耗时':>10} {'总耗时':>10}")
    print("-" * 50)
    print(f"{'策略A: 固定路径+固定顺序':<22} {tt_a:10.2f} {rt_a:10.2f} {total_a:10.2f}")
    print(f"{'策略B: 全局贪心算法':<22} {tt_b:10.2f} {rt_b:10.2f} {total_b:10.2f}")
    print(f"{'策略C: 固定路径+LOOK优化':<22} {tt_c:10.2f} {rt_c:10.2f} {total_c:10.2f}")
    print("=" * 50)

    # 优化效果百分比
    improve_vs_a = (total_a - total_c) / total_a * 100
    improve_vs_b = (total_b - total_c) / total_b * 100
    print(f"相比策略A，您的LOOK算法优化策略总耗时减少: {improve_vs_a:.2f}%")
    print(f"相比策略B，您的LOOK算法优化策略总耗时减少: {improve_vs_b:.2f}%")

    # 图表形式
    plt.style.use('seaborn-v0_8-whitegrid')
    labels = ['策略A\n(固定路径\n+固定顺序)', '策略B\n(全局贪心)', '策略C\n(固定路径\n+LOOK优化)']
    travel_times = [tt_a, tt_b, tt_c]
    rotation_times = [rt_a, rt_b, rt_c]

    fig, ax = plt.subplots(figsize=(10, 7))
    width = 0.5

    p1 = ax.bar(labels, travel_times, width, label='移动耗时 (s)')
    p2 = ax.bar(labels, rotation_times, width, bottom=travel_times, label='旋转耗时 (s)')

    ax.set_ylabel('总耗时 (秒)')
    ax.set_title(f'{GRID_COLS}x{GRID_ROWS} 网面绑扎任务效率对比分析', fontsize=16)
    ax.legend()

    # 在柱状图上显示总耗时
    for i, (tt, rt) in enumerate(zip(travel_times, rotation_times)):
        total_time = tt + rt
        ax.text(i, total_time + 5, f'{total_time:.1f}s', ha='center', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.show()