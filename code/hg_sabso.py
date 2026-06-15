import numpy as np
import random
import copy
import math

class HGSABSO:
    def __init__(self, dist_matrix, pop_size=50, max_iter=100, k=3, beta=0.2, gamma=0.6, T0=100.0, alpha=0.1, cooling_rate=0.95):
        self.dist_matrix = dist_matrix
        self.num_nodes = dist_matrix.shape[0]
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.k = min(k, self.num_nodes)
        self.beta = beta
        self.gamma = gamma
        self.T0 = T0
        self.alpha = alpha
        self.cooling_rate = cooling_rate
        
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

    def _hamming_distance(self, p1, p2):
        return sum(1 for a, b in zip(p1, p2) if a != b)

    def _kmeans_plus_plus(self):
        centers_idx = [random.randint(0, self.pop_size - 1)]
        while len(centers_idx) < self.k:
            distances = []
            for i in range(self.pop_size):
                min_d = min(self._hamming_distance(self.population[i], self.population[c]) for c in centers_idx)
                distances.append(min_d ** 2)
            
            dist_sum = sum(distances)
            if dist_sum == 0:
                centers_idx.append(random.choice([i for i in range(self.pop_size) if i not in centers_idx]))
            else:
                probs = [d / dist_sum for d in distances]
                next_c = np.random.choice(self.pop_size, p=probs)
                centers_idx.append(next_c)
                
        clusters = [[] for _ in range(self.k)]
        for i in range(self.pop_size):
            min_c = min(range(self.k), key=lambda c: self._hamming_distance(self.population[i], self.population[centers_idx[c]]))
            clusters[min_c].append(i)
            
        return clusters, centers_idx

    def _single_path_opt(self, path):
        if len(path) <= 1: return path
        new_path = list(path)
        if random.random() < 0.5:
            idx1, idx2 = random.sample(range(len(path)), 2)
            new_path[idx1], new_path[idx2] = new_path[idx2], new_path[idx1]
        else:
            idx1, idx2 = random.sample(range(len(path)), 2)
            val = new_path.pop(idx1)
            new_path.insert(idx2 if idx1 > idx2 else idx2 - 1, val)
        return new_path

    def _two_path_opt(self, p1, p2):
        if len(p1) <= 2: return p1
        n = len(p1)
        L = random.choice(p1)
        Snew = [L]
        
        s1_list = list(p1)
        s2_list = list(p2)
        
        while len(s1_list) > 2:
            idx1 = s1_list.index(L)
            idx2 = s2_list.index(L)
            
            s1_prev = s1_list[idx1 - 1]
            s1_next = s1_list[(idx1 + 1) % len(s1_list)]
            s2_prev = s2_list[idx2 - 1]
            s2_next = s2_list[(idx2 + 1) % len(s2_list)]
            
            candidates = list(set([s1_prev, s1_next, s2_prev, s2_next]))
            
            best_cand = candidates[0]
            min_dist = self.dist_matrix[L, best_cand]
            for cand in candidates[1:]:
                dist = self.dist_matrix[L, cand]
                if dist < min_dist:
                    min_dist = dist
                    best_cand = cand
                    
            Snew.append(best_cand)
            s1_list.remove(L)
            s2_list.remove(L)
            L = best_cand
            
        for node in s1_list:
            if node not in Snew:
                Snew.append(node)
                
        return Snew

    def _accept(self, new_fit, old_fit, T):
        if new_fit <= old_fit:
            return True
        else:
            delta = new_fit - old_fit
            # Equation 4-4: Metropolis criterion with arctan
            prob = math.exp(-math.atan(self.alpha * delta) / T)
            return random.random() < prob

    def run(self):
        if self.num_nodes <= 1:
            return [0] if self.num_nodes == 1 else [], 0, [0]*self.max_iter
            
        self._init_population()
        T = self.T0
        
        for iteration in range(self.max_iter):
            fitnesses = [self._calculate_fitness(p) for p in self.population]
            
            min_idx = np.argmin(fitnesses)
            if fitnesses[min_idx] < self.best_distance:
                self.best_distance = fitnesses[min_idx]
                self.best_path = copy.deepcopy(self.population[min_idx])
            self.history.append(self.best_distance)
            
            clusters, centers = self._kmeans_plus_plus()
            
            # Equation 4-3: Adaptive function
            p_adaptive = self.beta + (iteration / self.max_iter) * self.gamma
            
            new_population = []
            for i in range(self.pop_size):
                if random.random() < p_adaptive:
                    c_idx = random.randint(0, self.k - 1)
                    if clusters[c_idx]:
                        ind_idx = random.choice(clusters[c_idx])
                        new_ind = self._single_path_opt(self.population[ind_idx])
                    else:
                        new_ind = self._single_path_opt(self.population[i])
                else:
                    c1, c2 = random.sample(range(self.k), 2) if self.k >= 2 else (0, 0)
                    if clusters[c1] and clusters[c2]:
                        ind1 = random.choice(clusters[c1])
                        ind2 = random.choice(clusters[c2])
                        new_ind = self._two_path_opt(self.population[ind1], self.population[ind2])
                    else:
                        new_ind = self._single_path_opt(self.population[i])
                        
                new_fit = self._calculate_fitness(new_ind)
                old_fit = fitnesses[i]
                
                if self._accept(new_fit, old_fit, T):
                    new_population.append(new_ind)
                else:
                    new_population.append(self.population[i])
                    
            self.population = new_population
            T = T * self.cooling_rate
            
        return self.best_path, self.best_distance, self.history
