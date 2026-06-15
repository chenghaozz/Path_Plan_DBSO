import numpy as np
import random

def kmeans_plus_plus(targets, m, seed=None):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
        
    targets = np.array(targets)
    n = len(targets)
    
    if m >= n:
        return [[i] for i in range(n)] + [[] for _ in range(m - n)]
    
    # 1. Randomly choose first center
    centers = [targets[random.randint(0, n-1)]]
    
    # 2. Choose remaining centers
    while len(centers) < m:
        distances = []
        for point in targets:
            min_dist = min([np.sum((point - c)**2) for c in centers])
            distances.append(min_dist)
            
        distances = np.array(distances)
        dist_sum = np.sum(distances)
        
        if dist_sum == 0:
            probs = np.ones(n) / n
        else:
            probs = distances / dist_sum
            
        next_c_idx = np.random.choice(n, p=probs)
        centers.append(targets[next_c_idx])
        
    centers = np.array(centers)
    
    # 3. Standard K-Means assignment and update
    clusters = [-1] * n
    converged = False
    max_iters = 100
    iters = 0
    
    while not converged and iters < max_iters:
        # Assign
        new_clusters = []
        for point in targets:
            dists = [np.linalg.norm(point - c) for c in centers]
            new_clusters.append(np.argmin(dists))
            
        if new_clusters == clusters:
            converged = True
        clusters = new_clusters
        
        # Update centers
        for i in range(m):
            cluster_points = [targets[j] for j in range(n) if clusters[j] == i]
            if len(cluster_points) > 0:
                centers[i] = np.mean(cluster_points, axis=0)
        iters += 1
        
    # Return grouped indices
    groups = [[] for _ in range(m)]
    for i, c in enumerate(clusters):
        groups[c].append(i)
        
    return groups
