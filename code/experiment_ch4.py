import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Circle
import os
import time

from map_env import GridMap
from astar import build_distance_matrix
from kmeans_clustering import kmeans_plus_plus
from hg_sabso import HGSABSO
from ga import GA
from aco import ACO
from dbso import DBSO

def plot_multi_robot_paths(grid_map, paths_list, title, save_path):
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    cmap = mcolors.ListedColormap(['#f0f0f0', '#2c3e50'])
    ax.imshow(grid_map.grid, cmap=cmap, origin='lower', extent=[-0.5, grid_map.width-0.5, -0.5, grid_map.height-0.5])
    
    ax.set_xticks(np.arange(-.5, grid_map.width, 1), minor=True)
    ax.set_yticks(np.arange(-.5, grid_map.height, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle='-', linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)
    
    colors = ['#e74c3c', '#3498db', '#f1c40f', '#9b59b6', '#2ecc71']
    
    for r_idx, path in enumerate(paths_list):
        if len(path) == 0: continue
        color = colors[r_idx % len(colors)]
        path_x = [p[0] for p in path]
        path_y = [p[1] for p in path]
        ax.plot(path_x, path_y, color=color, linewidth=2.5, zorder=2, alpha=0.8, label=f"Robot {r_idx+1}")
        
        for i in range(0, len(path)-1, max(1, len(path)//20)):
            dx = path[i+1][0] - path[i][0]
            dy = path[i+1][1] - path[i][1]
            if dx != 0 or dy != 0:
                ax.annotate('', xy=(path[i+1][0], path[i+1][1]), xytext=(path[i][0], path[i][1]),
                            arrowprops=dict(arrowstyle="->", color=color, lw=1.5), zorder=2.5)

    for idx, (tx, ty) in enumerate(grid_map.targets):
        circle = Circle((tx, ty), radius=0.4, color='#7f8c8d', zorder=3)
        ax.add_patch(circle)
        ax.text(tx, ty, str(idx+1), color='white', fontsize=8, ha='center', va='center', fontweight='bold', zorder=4)
        
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)

def get_group_dist_matrix(dist_mat, group_indices):
    n = len(group_indices)
    sub_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            sub_mat[i, j] = dist_mat[group_indices[i], group_indices[j]]
    return sub_mat

def run_grouped_algo(algo_class, algo_name, groups, dist_mat, runs, max_iter, **algo_kwargs):
    print(f"Running {algo_name} ...")
    sum_dists = []
    best_overall_dist = float('inf')
    best_overall_paths = []
    best_history = None
    
    for run in range(runs):
        np.random.seed(run)
        total_dist = 0
        all_robot_paths = []
        hist_sum = np.zeros(max_iter)
        
        for group in groups:
            if len(group) <= 1:
                hist_sum += 0
                all_robot_paths.append(group)
                continue
            sub_dist_mat = get_group_dist_matrix(dist_mat, group)
            algo = algo_class(sub_dist_mat, max_iter=max_iter, **algo_kwargs)
            best_p, best_d, hist = algo.run()
            total_dist += best_d
            all_robot_paths.append([group[idx] for idx in best_p])
            hist_sum += np.array(hist)
            
        sum_dists.append(total_dist)
        if total_dist < best_overall_dist:
            best_overall_dist = total_dist
            best_overall_paths = all_robot_paths
            best_history = hist_sum
            
    print(f"{algo_name} - Best: {np.min(sum_dists):.3f}, Avg: {np.mean(sum_dists):.3f}")
    return best_overall_dist, best_overall_paths, best_history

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

def run_experiment_ch4(seed=100):
    np.random.seed(seed)
    width, height, num_targets = 50, 50, 50
    
    dist_mat_file = os.path.join(CACHE_DIR, f"dist_mat_{width}x{height}_{num_targets}_seed{seed}.npy")
    paths_dict_file = os.path.join(CACHE_DIR, f"paths_dict_{width}x{height}_{num_targets}_seed{seed}.npy")
    
    print(f"--- Generating {width}x{height} Map with {num_targets} Targets (seed={seed}) ---")
    grid_map = GridMap(width=width, height=height, num_targets=num_targets, complexity='complex', seed=seed)
    
    if os.path.exists(dist_mat_file) and os.path.exists(paths_dict_file):
        print("Loading cached distance matrix...")
        dist_mat = np.load(dist_mat_file)
        paths_dict = np.load(paths_dict_file, allow_pickle=True).item()
    else:
        print("Building Distance Matrix (this may take a while)...")
        dist_mat, paths_dict = build_distance_matrix(grid_map)
        np.save(dist_mat_file, dist_mat)
        np.save(paths_dict_file, paths_dict)
        
    grid_map.plot_environment(title=f"Environment (50x50, 50 targets)", save_path=os.path.join(CH4_RESULTS_DIR, "env_multi_50.png"))
    
    # 根据需求，如果只想跑 4 个机器人可以把数组改成 [4]，这里保留 3,4,5
    m_robots_list = [3, 4, 5]
    runs = 10
    max_iter = 100
    
    for m in m_robots_list:
        print(f"\n=== Experiment for {m} Robots ===")
        # 1. Clustering
        groups = kmeans_plus_plus(grid_map.targets, m, seed=42)
        print(f"Cluster sizes: {[len(g) for g in groups]}")
        
        # 2. Run Algorithms
        algorithms = [
            ("HG-SABSO", HGSABSO, {'pop_size': 60}),
            ("Grouped GA", GA, {'pop_size': 60}),
            ("Grouped ACO", ACO, {'num_ants': 50}),
            ("Grouped DBSO", DBSO, {'pop_size': 50})
        ]
        
        histories = {}
        colors = {'HG-SABSO': '#27ae60', 'Grouped GA': '#e74c3c', 'Grouped ACO': '#3498db', 'Grouped DBSO': '#9b59b6'}
        
        for name, cls, kwargs in algorithms:
            best_dist, best_paths, best_hist = run_grouped_algo(
                cls, f"{name} ({m} robots)", groups, dist_mat, runs, max_iter, **kwargs
            )
            
            # Visualize best path
            full_paths = generate_full_paths(best_paths, paths_dict, grid_map)
            save_name = os.path.join(CH4_RESULTS_DIR, f"path_{name.replace(' ', '_').replace('-', '').lower()}_{m}_robots.png")
            plot_multi_robot_paths(grid_map, full_paths, f"{name} Path ({m} Robots, Dist: {best_dist:.3f})", save_name)
            
            histories[name] = best_hist
            
        # 3. Convergence plot
        plt.figure(figsize=(10, 6), dpi=150)
        for name, hist in histories.items():
            plt.plot(hist, label=name, color=colors.get(name, '#000000'), linewidth=2)
            
        plt.xlabel('Iterations')
        plt.ylabel('Total Distance')
        plt.title(f'Convergence Comparison ({m} Robots)')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(CH4_RESULTS_DIR, f'convergence_{m}_robots.png'))
        plt.close('all')

if __name__ == "__main__":
    start = time.time()
    run_experiment_ch4(seed=98)
    print(f"Total time: {time.time() - start:.2f}s")
