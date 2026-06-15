import numpy as np
import random
import copy

class DBSO:
    def __init__(self, dist_matrix, pop_size=50, max_iter=100, k=3, p_replace=0.2, p_one=0.5, p_one_center=0.4, p_two_center=0.5):
        self.dist_matrix = dist_matrix
        self.num_nodes = dist_matrix.shape[0]
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.k = k
        self.p_replace = p_replace
        self.p_one = p_one
        self.p_one_center = p_one_center
        self.p_two_center = p_two_center
        
        self.population = []
        self.best_distance = float('inf')
        self.best_path = []
        self.history = []

    def _init_population(self):
        self.population = []
        for _ in range(self.pop_size):
            path = list(range(self.num_nodes))
            random.shuffle(path)
            self.population.append(path)

    def _calculate_fitness(self, path):
        if len(path) <= 1:
            return 0
        dist = 0
        for i in range(len(path) - 1):
            dist += self.dist_matrix[path[i], path[i+1]]
        dist += self.dist_matrix[path[-1], path[0]]
        return dist
        
    def _mutate(self, path):
        new_path = list(path)
        idx1, idx2 = random.sample(range(len(path)), 2)
        new_path[idx1], new_path[idx2] = new_path[idx2], new_path[idx1]
        return new_path
        
    def _crossover(self, p1, p2):
        size = len(p1)
        start, end = sorted(random.sample(range(size), 2))
        child = [-1] * size
        child[start:end] = p1[start:end]
        p2_idx = 0
        for i in range(size):
            if child[i] == -1:
                while p2[p2_idx] in child:
                    p2_idx += 1
                child[i] = p2[p2_idx]
        return child

    def run(self):
        if self.num_nodes <= 1:
            self.best_path = [0] if self.num_nodes == 1 else []
            self.best_distance = 0
            self.history = [0] * self.max_iter
            return self.best_path, self.best_distance, self.history

        self._init_population()
        
        for iteration in range(self.max_iter):
            fitnesses = [self._calculate_fitness(p) for p in self.population]
            
            min_idx = np.argmin(fitnesses)
            if fitnesses[min_idx] < self.best_distance:
                self.best_distance = fitnesses[min_idx]
                self.best_path = copy.deepcopy(self.population[min_idx])
            self.history.append(self.best_distance)
            
            sorted_indices = np.argsort(fitnesses)
            clusters = [[] for _ in range(self.k)]
            for i, idx in enumerate(sorted_indices):
                clusters[i % self.k].append(idx)
                
            centers = [c[0] for c in clusters if c]
            
            new_population = []
            
            for i in range(self.pop_size):
                if random.random() < self.p_replace:
                    path = list(range(self.num_nodes))
                    random.shuffle(path)
                    new_population.append(path)
                    continue
                    
                if random.random() < self.p_one:
                    c_idx = random.randint(0, len(clusters) - 1)
                    if random.random() < self.p_one_center:
                        ind_idx = centers[c_idx]
                    else:
                        ind_idx = random.choice(clusters[c_idx])
                    new_ind = self._mutate(self.population[ind_idx])
                else:
                    c1, c2 = random.sample(range(len(clusters)), 2) if len(clusters) >= 2 else (0, 0)
                    if random.random() < self.p_two_center:
                        ind1, ind2 = centers[c1], centers[c2]
                    else:
                        ind1 = random.choice(clusters[c1])
                        ind2 = random.choice(clusters[c2])
                    new_ind = self._crossover(self.population[ind1], self.population[ind2])
                    
                if self._calculate_fitness(new_ind) < fitnesses[i]:
                    new_population.append(new_ind)
                else:
                    new_population.append(self.population[i])
                    
            self.population = new_population
            
        return self.best_path, self.best_distance, self.history
