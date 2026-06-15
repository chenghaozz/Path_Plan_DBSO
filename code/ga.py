import numpy as np
import random
import copy

class GA:
    def __init__(self, dist_matrix, pop_size=100, max_iter=100, pc=0.8, pm=0.1):
        self.dist_matrix = dist_matrix
        self.num_nodes = dist_matrix.shape[0]
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.pc = pc
        self.pm = pm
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

    def _select(self, fitnesses):
        # Roulette wheel selection based on inverse of distance
        inv_fitnesses = [1.0 / (f + 1e-6) for f in fitnesses]
        total = sum(inv_fitnesses)
        probs = [f / total for f in inv_fitnesses]
        
        # Select parents
        indices = np.random.choice(len(self.population), size=self.pop_size, p=probs)
        new_population = [copy.deepcopy(self.population[i]) for i in indices]
        return new_population

    def _crossover(self, parent1, parent2):
        if random.random() > self.pc:
            return copy.deepcopy(parent1)
            
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        
        child = [-1] * size
        child[start:end] = parent1[start:end]
        
        p2_idx = 0
        for i in range(size):
            if child[i] == -1:
                while parent2[p2_idx] in child:
                    p2_idx += 1
                child[i] = parent2[p2_idx]
                
        return child

    def _mutate(self, path):
        if random.random() > self.pm:
            return path
            
        # Swap mutation
        idx1, idx2 = random.sample(range(len(path)), 2)
        path[idx1], path[idx2] = path[idx2], path[idx1]
        return path

    def run(self):
        if self.num_nodes <= 1:
            self.best_path = [0] if self.num_nodes == 1 else []
            self.best_distance = 0
            self.history = [0] * self.max_iter
            return self.best_path, self.best_distance, self.history

        self._init_population()
        
        for iteration in range(self.max_iter):
            fitnesses = [self._calculate_fitness(p) for p in self.population]
            
            # Record best
            min_idx = np.argmin(fitnesses)
            if fitnesses[min_idx] < self.best_distance:
                self.best_distance = fitnesses[min_idx]
                self.best_path = copy.deepcopy(self.population[min_idx])
                
            self.history.append(self.best_distance)
            
            # Selection
            selected_pop = self._select(fitnesses)
            
            # Crossover and Mutation
            new_pop = []
            for i in range(0, self.pop_size, 2):
                p1 = selected_pop[i]
                p2 = selected_pop[i+1] if i+1 < self.pop_size else selected_pop[0]
                
                c1 = self._crossover(p1, p2)
                c2 = self._crossover(p2, p1)
                
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                
                new_pop.extend([c1, c2])
                
            self.population = new_pop[:self.pop_size]
            
        return self.best_path, self.best_distance, self.history
