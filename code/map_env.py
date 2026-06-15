import numpy as np
import matplotlib.pyplot as plt
import random

class GridMap:
    def __init__(self, width=35, height=35, num_targets=20, complexity='simple', seed=None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=int)  # 0 for free, 1 for obstacle
        self.targets = []
        self.complexity = complexity
        self.num_targets = num_targets
        
        self._generate_obstacles()
        self._generate_targets()
        
    def _generate_obstacles(self):
        # Generate some obstacles (L-shapes, blocks, etc.)
        if self.complexity == 'simple':
            num_obs = 10
            for _ in range(num_obs):
                w = random.randint(2, 6)
                h = random.randint(2, 6)
                x = random.randint(0, self.width - w - 1)
                y = random.randint(0, self.height - h - 1)
                self.grid[y:y+h, x:x+w] = 1
        else:
            # Complex environment: balanced obstacles to show scheduling clearly
            num_obs = 35 # reasonable for 50x50
            for _ in range(num_obs):
                shape_type = random.choice(['block', 'long_wall_h', 'long_wall_v', 'L_shape'])
                
                if shape_type == 'block':
                    w = random.randint(2, 5)
                    h = random.randint(2, 5)
                    x = random.randint(0, max(0, self.width - w - 1))
                    y = random.randint(0, max(0, self.height - h - 1))
                    self.grid[y:y+h, x:x+w] = 1
                
                elif shape_type == 'long_wall_h':
                    w = random.randint(8, 12)
                    h = random.randint(1, 2)
                    x = random.randint(0, max(0, self.width - w - 1))
                    y = random.randint(0, max(0, self.height - h - 1))
                    self.grid[y:y+h, x:x+w] = 1
                    
                elif shape_type == 'long_wall_v':
                    w = random.randint(1, 2)
                    h = random.randint(8, 12)
                    x = random.randint(0, max(0, self.width - w - 1))
                    y = random.randint(0, max(0, self.height - h - 1))
                    self.grid[y:y+h, x:x+w] = 1
                    
                elif shape_type == 'L_shape':
                    w = random.randint(4, 7)
                    h = random.randint(4, 7)
                    x = random.randint(0, max(0, self.width - w - 1))
                    y = random.randint(0, max(0, self.height - h - 1))
                    self.grid[y:y+h, x:x+w] = 1
                    # Clear a sub-block to make L shape
                    cw = random.randint(2, w-1)
                    ch = random.randint(2, h-1)
                    cx = x + random.randint(0, w-cw)
                    cy = y + random.randint(0, h-ch)
                    self.grid[cy:cy+ch, cx:cx+cw] = 0

    def _generate_targets(self):
        # 找到地图中最大的连通区域，确保所有目标点都在同一个连通区内
        visited = set()
        components = []
        for y in range(self.height):
            for x in range(self.width):
                if self.grid[y, x] == 0 and (x, y) not in visited:
                    # Flood fill (8-way connectivity with diagonal collision check)
                    comp = []
                    queue = [(x, y)]
                    visited.add((x, y))
                    while queue:
                        cx, cy = queue.pop(0)
                        comp.append((cx, cy))
                        for dx, dy in [(0,1), (1,0), (0,-1), (-1,0), (1,1), (-1,-1), (1,-1), (-1,1)]:
                            nx, ny = cx+dx, cy+dy
                            if 0 <= nx < self.width and 0 <= ny < self.height and self.grid[ny, nx] == 0:
                                # Prevent diagonal corner cutting through two obstacles
                                if dx != 0 and dy != 0:
                                    if self.grid[cy, nx] == 1 and self.grid[ny, cx] == 1:
                                        continue
                                if (nx, ny) not in visited:
                                    visited.add((nx, ny))
                                    queue.append((nx, ny))
                    components.append(comp)
                    
        if not components:
            return
            
        largest_comp = max(components, key=len)
        if self.num_targets > len(largest_comp):
            raise ValueError(
                f"Cannot place {self.num_targets} targets in the largest connected free area "
                f"with only {len(largest_comp)} cells."
            )
        
        # 仅在这个最大的连通区域内随机生成目标点
        while len(self.targets) < self.num_targets:
            candidate = random.choice(largest_comp)
            if candidate not in self.targets:
                self.targets.append(candidate)
                
    def plot_environment(self, title="Map Environment", save_path=None):
        import matplotlib.colors as mcolors
        from matplotlib.patches import Circle
        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
        
        # Custom colormap: 0=light #f0f0f0, 1=dark #2c3e50
        cmap = mcolors.ListedColormap(['#f0f0f0', '#2c3e50'])
        ax.imshow(self.grid, cmap=cmap, origin='lower', extent=[-0.5, self.width-0.5, -0.5, self.height-0.5])
        
        # Grid lines
        ax.set_xticks(np.arange(-.5, self.width, 1), minor=True)
        ax.set_yticks(np.arange(-.5, self.height, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle='-', linewidth=1)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(which="major", labelsize=8)
        
        # Plot targets
        for idx, (tx, ty) in enumerate(self.targets):
            circle = Circle((tx, ty), radius=0.4, color='#e74c3c', zorder=3)
            ax.add_patch(circle)
            ax.text(tx, ty, str(idx+1), color='white', fontsize=8, ha='center', va='center', fontweight='bold', zorder=4)
            
        ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

    def plot_map(self, path=None, title="Path Planning", save_path=None, show=True):
        import matplotlib.colors as mcolors
        from matplotlib.patches import Circle
        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
        
        cmap = mcolors.ListedColormap(['#f0f0f0', '#2c3e50'])
        ax.imshow(self.grid, cmap=cmap, origin='lower', extent=[-0.5, self.width-0.5, -0.5, self.height-0.5])
        
        ax.set_xticks(np.arange(-.5, self.width, 1), minor=True)
        ax.set_yticks(np.arange(-.5, self.height, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle='-', linewidth=1)
        ax.tick_params(which="minor", bottom=False, left=False)
        
        # Plot path
        if path is not None and len(path) > 0:
            path_x = [p[0] for p in path]
            path_y = [p[1] for p in path]
            ax.plot(path_x, path_y, color='#3498db', linewidth=2.5, zorder=2, alpha=0.8)
            # Plot direction arrows sporadically
            for i in range(0, len(path)-1, max(1, len(path)//20)):
                dx = path[i+1][0] - path[i][0]
                dy = path[i+1][1] - path[i][1]
                if dx != 0 or dy != 0:
                    ax.annotate('', xy=(path[i+1][0], path[i+1][1]), xytext=(path[i][0], path[i][1]),
                                arrowprops=dict(arrowstyle="->", color='#2980b9', lw=1.5), zorder=2.5)
        
        # Plot targets
        for idx, (tx, ty) in enumerate(self.targets):
            color = '#27ae60' if idx == 0 else '#e74c3c'  # Start point is green
            circle = Circle((tx, ty), radius=0.4, color=color, zorder=3)
            ax.add_patch(circle)
            ax.text(tx, ty, str(idx+1), color='white', fontsize=8, ha='center', va='center', fontweight='bold', zorder=4)
            
        ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
            plt.close(fig)
        elif show:
            plt.show()
        else:
            return fig, ax

if __name__ == '__main__':
    # Test simple map
    simple_map = GridMap(complexity='simple', num_targets=20, seed=42)
    simple_map.plot_map(title="Simple Environment")
    
    # Test complex map
    complex_map = GridMap(complexity='complex', num_targets=40, seed=42)
    complex_map.plot_map(title="Complex Environment")
