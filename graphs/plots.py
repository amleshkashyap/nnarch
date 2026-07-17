# WARNING: majority of the code and comments are generated via some LLM

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. Create a fine grid for y and z axes within (-1, 1)
y = np.linspace(-1, 1, 200)
z = np.linspace(-1, 1, 200)
Y, Z = np.meshgrid(y, z)

# 2. Calculate X using your equation
X = Y + 3 * (Z**2)

# 3. Mask out X values that fall outside the (0, 4) boundary
X_masked = np.ma.masked_where((X < 0) | (X > 4), X)

# 4. Set up the 3D plot
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# 5. Plot the surface (viridis colormap helps show depth)
surf = ax.plot_surface(X_masked, Y, Z, cmap='viridis', edgecolor='none', alpha=0.9)

# 6. Strictly enforce your requested axis limits
ax.set_xlim(0, 4)
ax.set_ylim(-1, 1)
ax.set_zlim(-1, 1) # Z-axis automatically points upward by default

# Add labels
ax.set_xlabel('X Axis')
ax.set_ylabel('Y Axis')
ax.set_zlabel('Z Axis')
ax.set_title('$x = y + 3z^2$')

plt.show()