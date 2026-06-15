import numpy as np
import random

class ACO:
    def __init__(self, dist_matrix, num_ants=50, max_iter=100, alpha=1.0, beta=2.0, rho=0.1, q=100):
        self.dist_matrix = dist_matrix
        self.num_nodes = dist_matrix.shape[0]
        self.num_ants = num_ants
        self.max_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q
        
        # Pheromone matrix
        self.pheromone = np.ones((self.num_nodes, self.num_nodes))
        
        # Heuristic information (inverse of distance)
        with np.errstate(divide='ignore'):
            self.heuristic = 1.0 / self.dist_matrix
        self.heuristic[np.isinf(self.heuristic)] = 0
        
        self.best_distance = float('inf')
        self.best_path = []
        self.history = []

    def _calculate_distance(self, path):
        if len(path) <= 1:
            return 0
        dist = 0
        for i in range(len(path) - 1):
            dist += self.dist_matrix[path[i], path[i+1]]
        dist += self.dist_matrix[path[-1], path[0]]
        return dist

    def run(self):
        if self.num_nodes <= 1:
            self.best_path = [0] if self.num_nodes == 1 else []
            self.best_distance = 0
            self.history = [0] * self.max_iter
            return self.best_path, self.best_distance, self.history

        for iteration in range(self.max_iter):
            paths = []
            distances = []
            
            for ant in range(self.num_ants):
                current_node = random.randint(0, self.num_nodes - 1)
                path = [current_node]
                visited = set(path)
                
                while len(path) < self.num_nodes:
                    probs = np.zeros(self.num_nodes)
                    for next_node in range(self.num_nodes):
                        if next_node not in visited:
                            p = self.pheromone[current_node, next_node] ** self.alpha
                            h = self.heuristic[current_node, next_node] ** self.beta
                            probs[next_node] = p * h
                            
                    probs_sum = np.sum(probs)
                    if probs_sum == 0:
                        # Fallback to random choice if probabilities are 0
                        unvisited = [n for n in range(self.num_nodes) if n not in visited]
                        next_node = random.choice(unvisited)
                    else:
                        probs = probs / probs_sum
                        next_node = np.random.choice(self.num_nodes, p=probs)
                        
                    path.append(next_node)
                    visited.add(next_node)
                    current_node = next_node
                    
                dist = self._calculate_distance(path)
                paths.append(path)
                distances.append(dist)
                
                if dist < self.best_distance:
                    self.best_distance = dist
                    self.best_path = list(path)
                    
            self.history.append(self.best_distance)
            
            # Update pheromones
            self.pheromone = (1 - self.rho) * self.pheromone
            for path, dist in zip(paths, distances):
                delta = self.q / dist
                for i in range(len(path) - 1):
                    self.pheromone[path[i], path[i+1]] += delta
                    self.pheromone[path[i+1], path[i]] += delta
                self.pheromone[path[-1], path[0]] += delta
                self.pheromone[path[0], path[-1]] += delta
                
        return self.best_path, self.best_distance, self.history
