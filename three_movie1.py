# =========================================================================
# Script: Dual Strategy Comparison Simulation (S-Shaped Three-Track Loop Path)
# Author: Gemini
# Date: 2025/09/16
#
# Final Version Features:
# 1. S-shaped movement along three odd-numbered column tracks on a 5x5 grid.
# 2. Accurately compare "Reset to Zero" and "LOOK Continuous Optimization" strategies.
# 3. Calculate and display total rotation angle and efficiency improvement.
# =========================================================================
import numpy as np
import matplotlib.pyplot as plt
import math

# --- 1. Simulation Core Parameters ---
GRID_COLS, GRID_ROWS = 5, 5
GRID_SPACING = 200.0
INITIAL_ANGLE_DEG = 0.0
ROTATION_STEP_DEG = 7.0  # Adjustable rotation speed
PAUSE_DURATION = 0.5
SKIP_PAUSE = 0.05

# Define pre-completed nodes (yellow dots)
PRE_COMPLETED_COORDS = {
    (1, 0),  # Cell(0,0), bottom-right
    (1, 2),  # Cell(0,2), bottom-right
    (2, 4),  # Cell(2,4), top-left
    (5, 4),  # Cell(4,4), top-right
    (0, 4),  # Cell(0,4), bottom-left
    (3, 2),  # Cell(2,2), bottom-right
    (4, 1),  # Cell(4,0), top-left
    (4, 5),  # Cell(4,4), top-left
}


# --- 2. Helper Functions ---
def get_tasks_on_path(path):
    tasks = []
    for node in path:
        x, y = node['cell_id']
        corners = {
            (x, y): {'id': (x, y, 0), 'angle': -135}, (x + 1, y): {'id': (x, y, 1), 'angle': -45},
            (x, y + 1): {'id': (x, y, 2), 'angle': 135}, (x + 1, y + 1): {'id': (x, y, 3), 'angle': 45}
        }
        for coord, task_info in corners.items():
            tasks.append({'id': task_info['id'], 'pos': np.array(coord) * GRID_SPACING,
                          'angle': task_info['angle'], 'is_completed': coord in PRE_COMPLETED_COORDS})
    return tasks


# Generate the full S-shaped, skipping path
def generate_s_path(cols, rows, spacing):
    path = []
    y_indices_to_visit = range(0, rows, 2)  # Visit even-numbered rows
    x_indices_to_visit = range(0, cols, 2)  # Visit odd-numbered columns

    for i, x in enumerate(x_indices_to_visit):
        # Determine vertical direction based on the column visit order
        current_y_indices = y_indices_to_visit if i % 2 == 0 else reversed(y_indices_to_visit)
        for y in current_y_indices:
            path.append({'pos': np.array([x + 0.5, y + 0.5]) * spacing, 'cell_id': (x, y)})
    return path


# (look_scheduler function remains unchanged)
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


# --- 3. Plotting and Animation Functions ---
fig, ax = plt.subplots(figsize=(10, 10))
plt.ion()


def update_plot(title, robot_pos, robot_angle_deg, total_rotation, all_tasks, completed_ids, planned_path=None):
    ax.clear(); ax.set_aspect('equal'); ax.grid(True, linestyle=':');
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("X-Coordinate (mm)"); ax.set_ylabel("Y-Coordinate (mm)")
    ax.set_xlim(-GRID_SPACING, (GRID_COLS + 1) * GRID_SPACING); ax.set_ylim(-GRID_SPACING, (GRID_ROWS + 1) * GRID_SPACING)

    if planned_path:
        path_points = np.array([node['pos'] for node in planned_path])
        ax.plot(path_points[:, 0], path_points[:, 1], 'r--', alpha=0.5, label='Planned Path')

    rem_pos = np.array([t['pos'] for t in all_tasks if t['id'] not in completed_ids and not t['is_completed']])
    com_pos = np.array([t['pos'] for t in all_tasks if t['id'] in completed_ids])
    pre_com_pos = np.array([t['pos'] for t in all_tasks if t['is_completed']])
    if rem_pos.size > 0: ax.plot(rem_pos[:, 0], rem_pos[:, 1], 'ro', markersize=8, alpha=0.5, label='To-Do')
    if com_pos.size > 0: ax.plot(com_pos[:, 0], com_pos[:, 1], 'go', markersize=8, label='Completed')
    if pre_com_pos.size > 0: ax.plot(pre_com_pos[:, 0], pre_com_pos[:, 1], 'yo', markersize=8, label='Pre-Completed (Skipped)')

    ax.plot(robot_pos[0], robot_pos[1], 'ks', markersize=12)
    ax.quiver(robot_pos[0], robot_pos[1], math.cos(math.radians(robot_angle_deg)), math.sin(math.radians(robot_angle_deg)),
              scale=5, color='b', width=0.01)

    # Display cumulative rotation angle on the plot
    ax.text(0.05, 0.95, f'Total Rotation: {total_rotation:.1f}°', transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5))

    ax.legend(loc='upper right'); plt.draw(); plt.pause(0.001)


def animate_rotation(title, start_angle, end_angle, robot_pos, total_rotation, all_tasks, completed_ids, planned_path):
    angle_diff = (end_angle - start_angle + 180) % 360 - 180
    num_steps = int(abs(angle_diff) / ROTATION_STEP_DEG);
    total_rotation += abs(angle_diff)
    if num_steps == 0: return end_angle, total_rotation

    step_angle = angle_diff / num_steps;
    current_angle = start_angle
    for _ in range(num_steps):
        current_angle += step_angle
        update_plot(title, robot_pos, current_angle, total_rotation, all_tasks, completed_ids, planned_path)
    return end_angle, total_rotation


# --- 4. Main Simulation Function for a Strategy ---
def run_simulation(strategy_name, all_tasks, planned_path):
    robot_pos, robot_angle_deg = np.array([-0.5, 0.5]) * GRID_SPACING, INITIAL_ANGLE_DEG
    completed_ids = set()
    total_rotation = 0

    update_plot(f"Start: {strategy_name}", robot_pos, robot_angle_deg, total_rotation, all_tasks, completed_ids,
                planned_path)
    plt.pause(2)

    for node in planned_path:
        robot_pos = node['pos']
        update_plot(f"{strategy_name}: Moving...", robot_pos, robot_angle_deg, total_rotation, all_tasks, completed_ids,
                    planned_path)
        plt.pause(0.5)

        start_angle_for_cell = 0.0
        if strategy_name == "Strategy 2: LOOK Continuous Optimization":
            start_angle_for_cell = robot_angle_deg
        else:  # Strategy 1 needs to reset to zero
            if abs(robot_angle_deg - 0.0) > 1:
                robot_angle_deg, total_rotation = animate_rotation(f"{strategy_name}: Resetting Arrow...", robot_angle_deg,
                                                                   0.0, robot_pos, total_rotation, all_tasks,
                                                                   completed_ids, planned_path)

        cell_id = node['cell_id']
        tasks_in_cell = [t for t in all_tasks if t['id'][0] == cell_id[0] and t['id'][1] == cell_id[1]]

        angles_to_do = [t['angle'] for t in tasks_in_cell if not t['is_completed']]

        tying_order = []
        if angles_to_do:
            if strategy_name == "Strategy 2: LOOK Continuous Optimization":
                tying_order = look_scheduler(start_angle_for_cell, angles_to_do)
            else:  # Strategy 1 uses a fixed order (positive then negative angles)
                tying_order = sorted([a for a in angles_to_do if a >= 0]) + sorted([a for a in angles_to_do if a < 0])

            for angle in tying_order:
                robot_angle_deg, total_rotation = animate_rotation(f"{strategy_name}: Working...", robot_angle_deg,
                                                                   angle, robot_pos, total_rotation, all_tasks,
                                                                   completed_ids, planned_path)
                plt.pause(SKIP_PAUSE)

        # Strategy 1 resets to zero again after finishing the cell
        if strategy_name == "Strategy 1: Reset to Zero" and abs(robot_angle_deg - 0.0) > 1:
            robot_angle_deg, total_rotation = animate_rotation(f"{strategy_name}: Work Done, Resetting...", robot_angle_deg,
                                                               0.0, robot_pos, total_rotation, all_tasks, completed_ids,
                                                               planned_path)

        for task in tasks_in_cell:
            if not task['is_completed']: completed_ids.add(task['id'])

        update_plot(f"{strategy_name}: Waypoint Cleared", robot_pos, robot_angle_deg, total_rotation, all_tasks,
                    completed_ids, planned_path)
        plt.pause(PAUSE_DURATION)

    print(f"{strategy_name} - Total Rotation Angle: {total_rotation:.1f}°")
    return total_rotation


# --- 5. Main Program ---
if __name__ == "__main__":
    s_path = generate_s_path(GRID_COLS, GRID_ROWS, GRID_SPACING)
    all_tasks = get_tasks_on_path(s_path)

    # Run Strategy 1
    total_rotation1 = run_simulation("Strategy 1: Reset to Zero", all_tasks, s_path)
    plt.pause(3)

    # Run Strategy 2
    total_rotation2 = run_simulation("Strategy 2: LOOK Continuous Optimization", all_tasks, s_path)
    plt.pause(3)

    # Final Summary
    ax.clear()
    ax.text(0.5, 0.6, "S-Path Simulation Comparison Complete", ha='center', va='center', fontsize=20)
    ax.text(0.5, 0.45, f"Strategy 1 (Reset to Zero) Total Rotation: {total_rotation1:.1f}°", ha='center', va='center', fontsize=16)
    ax.text(0.5, 0.35, f"Strategy 2 (LOOK Opt.) Total Rotation: {total_rotation2:.1f}°", ha='center', va='center', fontsize=16,
            color='b')
    improvement = (total_rotation1 - total_rotation2) / total_rotation1 * 100
    ax.text(0.5, 0.2, f"Efficiency Improvement: {improvement:.2f}%", ha='center', va='center', fontsize=18, color='g')
    plt.axis('off');
    plt.draw()

    print("\n--- Final Comparison Results ---")
    print(f"Strategy 1 (Reset to Zero) Total Rotation: {total_rotation1:.1f}°")
    print(f"Strategy 2 (LOOK Opt.) Total Rotation: {total_rotation2:.1f}°")
    print(f"Efficiency Improvement: {improvement:.2f}%")

    plt.ioff()
    plt.show()