import os
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.animation as animation
from matplotlib.patches import Circle

from map_env import GridMap
from astar import build_distance_matrix
from kmeans_clustering import kmeans_plus_plus
from hg_sabso import HGSABSO
from ga import GA
from aco import ACO
from dbso import DBSO
import argparse

# Define cache directory so we can reuse distance matrices from the experiment
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)

def get_group_dist_matrix(dist_mat, group_indices):
    n = len(group_indices)
    sub_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            sub_mat[i, j] = dist_mat[group_indices[i], group_indices[j]]
    return sub_mat

def generate_full_paths(best_overall_paths, paths_dict, grid_map):
    full_robot_paths = []
    for r_path_idx in best_overall_paths:
        full_path = []
        if len(r_path_idx) > 1:
            for i in range(len(r_path_idx) - 1):
                segment = paths_dict[(r_path_idx[i], r_path_idx[i+1])]
                if segment: full_path.extend(segment[:-1])
            segment = paths_dict[(r_path_idx[-1], r_path_idx[0])]
            if segment: full_path.extend(segment)
        elif len(r_path_idx) == 1:
            full_path = [grid_map.targets[r_path_idx[0]]]
        full_robot_paths.append(full_path)
    return full_robot_paths

def main():
    parser = argparse.ArgumentParser(description="Multi-Robot Path Planning Animation")
    parser.add_argument('--algo', type=str, default='HGSABSO', choices=['HGSABSO', 'GA', 'ACO', 'DBSO'],
                        help="Select the algorithm to demonstrate.")
    args = parser.parse_args()
    
    algo_name = args.algo
    
    seed = 98
    np.random.seed(seed)
    width, height, num_targets = 50, 50, 50
    m_robots = 4
    
    print("Initializing environment...")
    grid_map = GridMap(width=width, height=height, num_targets=num_targets, complexity='complex', seed=seed)
    
    dist_mat_file = os.path.join(CACHE_DIR, f"dist_mat_{width}x{height}_{num_targets}_seed{seed}.npy")
    paths_dict_file = os.path.join(CACHE_DIR, f"paths_dict_{width}x{height}_{num_targets}_seed{seed}.npy")
    
    if os.path.exists(dist_mat_file) and os.path.exists(paths_dict_file):
        print("Loading cached distance matrix...")
        dist_mat = np.load(dist_mat_file)
        paths_dict = np.load(paths_dict_file, allow_pickle=True).item()
    else:
        print("Building Distance Matrix (this may take a while)...")
        dist_mat, paths_dict = build_distance_matrix(grid_map)
        np.save(dist_mat_file, dist_mat)
        np.save(paths_dict_file, paths_dict)
        
    print("Clustering targets for 4 robots...")
    groups = kmeans_plus_plus(grid_map.targets, m_robots, seed=42)
    
    print(f"Running {algo_name} path planning...")
    best_paths = []
    for group in groups:
        if len(group) <= 1:
            best_paths.append(group)
            continue
        sub_dist_mat = get_group_dist_matrix(dist_mat, group)
        # Running the algorithm for 100 iterations as in the experiment
        if algo_name == 'HGSABSO':
            algo = HGSABSO(sub_dist_mat, max_iter=100, pop_size=60)
        elif algo_name == 'GA':
            algo = GA(sub_dist_mat, max_iter=100, pop_size=60)
        elif algo_name == 'ACO':
            algo = ACO(sub_dist_mat, max_iter=100, num_ants=50)
        elif algo_name == 'DBSO':
            algo = DBSO(sub_dist_mat, max_iter=100, pop_size=50)
            
        best_p, _, _ = algo.run()
        best_paths.append([group[idx] for idx in best_p])
        
    print("Generating full grid paths...")
    full_paths = generate_full_paths(best_paths, paths_dict, grid_map)
    
    # ---------------- Animation Setup ----------------
    print("Setting up animation...")
    # Enable interactive mode to ensure the window pops up properly
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
    cmap = mcolors.ListedColormap(['#f0f0f0', '#2c3e50'])
    ax.imshow(grid_map.grid, cmap=cmap, origin='lower', extent=[-0.5, grid_map.width-0.5, -0.5, grid_map.height-0.5])
    
    ax.set_xticks(np.arange(-.5, grid_map.width, 1), minor=True)
    ax.set_yticks(np.arange(-.5, grid_map.height, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle='-', linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)
    
    # Draw targets
    for idx, (tx, ty) in enumerate(grid_map.targets):
        circle = Circle((tx, ty), radius=0.4, color='#7f8c8d', zorder=3)
        ax.add_patch(circle)
        ax.text(tx, ty, str(idx+1), color='white', fontsize=8, ha='center', va='center', fontweight='bold', zorder=4)
        
    colors = ['#e74c3c', '#3498db', '#f1c40f', '#9b59b6']
    
    # Plot elements that will be updated dynamically
    lines = []
    points = []
    for i in range(m_robots):
        color = colors[i % len(colors)]
        line, = ax.plot([], [], color=color, linewidth=2.5, zorder=2, alpha=0.8, label=f"Robot {i+1}")
        # Robot's current position marker
        point, = ax.plot([], [], marker='o', markersize=10, color=color, zorder=5, markeredgecolor='white', markeredgewidth=1.5)
        lines.append(line)
        points.append(point)
        
    ax.set_title(f"Multi-Robot Path Planning Animation ({algo_name}, 4 Robots)", fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    
    max_frames = max([len(p) for p in full_paths]) if full_paths else 0
    
    def init():
        for line, point in zip(lines, points):
            line.set_data([], [])
            point.set_data([], [])
        return lines + points

    # Animation speed control (skip some frames if the path is very long to make animation faster)
    step_size = max(1, max_frames // 200) # Aim for around 200 frames total
    total_frames = max_frames // step_size + 1

    def update(frame):
        current_idx = frame * step_size
        for i, path in enumerate(full_paths):
            if not path:
                continue
            idx = min(current_idx, len(path) - 1)
            
            # Update path line
            path_x = [p[0] for p in path[:idx+1]]
            path_y = [p[1] for p in path[:idx+1]]
            lines[i].set_data(path_x, path_y)
            
            # Update robot position
            points[i].set_data([path[idx][0]], [path[idx][1]])
            
        return lines + points

    ani = animation.FuncAnimation(fig, update, frames=total_frames, init_func=init, blit=True, interval=50, repeat=False)
    
    plt.tight_layout()
    print(f"Animation starting... Total frames: {total_frames} (Close the plot window to exit)")
    plt.show(block=True)
    plt.ioff()

if __name__ == "__main__":
    main()
