import numpy as np
import heapq

class Node:
    def __init__(self, x, y, cost=0, heuristic=0, parent=None):
        self.x = x
        self.y = y
        self.cost = cost
        self.heuristic = heuristic
        self.parent = parent
        
    @property
    def f(self):
        return self.cost + self.heuristic
        
    def __lt__(self, other):
        return self.f < other.f

def astar(grid_map, start, goal):
    """
    grid_map: 2D numpy array, 0 is free, 1 is obstacle.
    start, goal: tuple (x, y)
    """
    height, width = grid_map.shape
    
    # Directions: 8 connectivity
    directions = [(0, 1, 1), (1, 0, 1), (0, -1, 1), (-1, 0, 1),
                  (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2)),
                  (-1, 1, np.sqrt(2)), (-1, -1, np.sqrt(2))]
                  
    def heuristic(a, b):
        return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)
        
    open_set = []
    closed_set = set()
    
    start_node = Node(start[0], start[1], 0, heuristic(start, goal))
    heapq.heappush(open_set, start_node)
    
    # For keeping track of best nodes
    node_map = {start: start_node}
    
    while open_set:
        current = heapq.heappop(open_set)
        
        if (current.x, current.y) == goal:
            path = []
            while current:
                path.append((current.x, current.y))
                current = current.parent
            return path[::-1], node_map[goal].cost
            
        closed_set.add((current.x, current.y))
        
        for dx, dy, cost in directions:
            nx, ny = current.x + dx, current.y + dy
            
            if not (0 <= nx < width and 0 <= ny < height):
                continue
                
            if grid_map[ny, nx] == 1:
                continue
                
            # Check diagonal collision (don't cut corners through walls)
            if dx != 0 and dy != 0:
                if grid_map[current.y, nx] == 1 and grid_map[ny, current.x] == 1:
                    continue
                    
            neighbor_pos = (nx, ny)
            if neighbor_pos in closed_set:
                continue
                
            g_cost = current.cost + cost
            h_cost = heuristic(neighbor_pos, goal)
            
            if neighbor_pos not in node_map or g_cost < node_map[neighbor_pos].cost:
                neighbor_node = Node(nx, ny, g_cost, h_cost, current)
                node_map[neighbor_pos] = neighbor_node
                heapq.heappush(open_set, neighbor_node)
                
    return None, float('inf')

def build_distance_matrix(grid_obj):
    n = len(grid_obj.targets)
    dist_matrix = np.zeros((n, n))
    paths = {}
    
    # Calculate shortest path between all pairs of targets
    # Since it's undirected, dist(i,j) = dist(j,i)
    # print(\"Building Distance Matrix...\")
    for i in range(n):
        for j in range(i+1, n):
            start = grid_obj.targets[i]
            goal = grid_obj.targets[j]
            path, cost = astar(grid_obj.grid, start, goal)
            dist_matrix[i, j] = cost
            dist_matrix[j, i] = cost
            paths[(i, j)] = path
            paths[(j, i)] = path[::-1] if path else None
            
    return dist_matrix, paths

if __name__ == "__main__":
    from map_env import GridMap
    m = GridMap(num_targets=5, seed=1)
    dist_mat, _ = build_distance_matrix(m)
    print(dist_mat)
