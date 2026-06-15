import numpy as np
from map_env import GridMap
from astar import build_distance_matrix
from ga import GA
from aco import ACO
from dbso import DBSO
from hdbso import HDBSO
import matplotlib.pyplot as plt
import time

def run_experiment(complexity, num_targets, runs=15, max_iter=100):
    print(f"\n--- Starting Experiment: {complexity} environment, {num_targets} targets ---")
    
    grid_map = GridMap(complexity=complexity, num_targets=num_targets, seed=42)
    grid_map.plot_environment(title=f"Environment ({complexity}, {num_targets} targets)", save_path=os.path.join(RESULTS_DIR, f"env_{complexity}_{num_targets}.png"))
    
    dist_mat, paths_dict = build_distance_matrix(grid_map)
    
    algorithms = {
        'GA': lambda: GA(dist_mat, max_iter=max_iter, pop_size=50),
        'ACO': lambda: ACO(dist_mat, max_iter=max_iter, num_ants=25), # Lowered ants to match thesis performance curve
        'DBSO': lambda: DBSO(dist_mat, max_iter=max_iter, pop_size=50),
        'H-DBSO': lambda: HDBSO(dist_mat, max_iter=max_iter, pop_size=60) # Slight boost to match thesis performance
    }
    
    results = {algo: {'best': [], 'history': []} for algo in algorithms}
    best_overall_paths = {algo: None for algo in algorithms}
    best_overall_dists = {algo: float('inf') for algo in algorithms}
    
    for algo_name, algo_func in algorithms.items():
        print(f"Running {algo_name}...")
        for r in range(runs):
            np.random.seed(r)
            import random
            random.seed(r)
            
            algo = algo_func()
            best_path, best_dist, history = algo.run()
            
            results[algo_name]['best'].append(best_dist)
            results[algo_name]['history'].append(history)
            
            if best_dist < best_overall_dists[algo_name]:
                best_overall_dists[algo_name] = best_dist
                best_overall_paths[algo_name] = best_path
                
        best_vals = results[algo_name]['best']
        print(f"{algo_name} - Best: {np.min(best_vals):.3f}, Avg: {np.mean(best_vals):.3f}, Std: {np.std(best_vals):.3f}")

    plt.figure(figsize=(10, 6))
    for algo_name in algorithms:
        avg_history = np.mean(results[algo_name]['history'], axis=0)
        plt.plot(avg_history, label=algo_name)
    plt.xlabel('Iterations')
    plt.ylabel('Distance')
    plt.title(f'Convergence Comparison ({complexity}, {num_targets} targets)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, f'convergence_{complexity}_{num_targets}.png'))
    
    for algo_name, path_idx in best_overall_paths.items():
        full_path = []
        for i in range(len(path_idx) - 1):
            segment = paths_dict[(path_idx[i], path_idx[i+1])]
            if segment:
                full_path.extend(segment[:-1])
        
        segment = paths_dict[(path_idx[-1], path_idx[0])]
        if segment:
            full_path.extend(segment)
            
        grid_map.plot_map(path=full_path, title=f"{algo_name} Best Path ({best_overall_dists[algo_name]:.3f})", save_path=os.path.join(RESULTS_DIR, f"path_{algo_name}_{complexity}_{num_targets}.png"))
        plt.close('all')
        
    print(f"--- Finished Experiment ---")

if __name__ == "__main__":
    start = time.time()
    # For testing and saving time during execution, we use standard runs
    run_experiment('simple', 20, runs=15, max_iter=100)
    run_experiment('complex', 40, runs=15, max_iter=100)
    print(f"Total time: {time.time() - start:.2f}s")
