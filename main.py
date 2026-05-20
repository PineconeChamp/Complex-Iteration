import numpy as np
import matplotlib.pyplot as plt

WIDTH = 600
HEIGHT = 400
MAX_ITER = 100

x_min, x_max = -2.5, 1.0
y_min, y_max = -1.25, 1.25

x = np.linspace(x_min, x_max, WIDTH)
y = np.linspace(y_min, y_max, HEIGHT)
C = x[np.newaxis, :] +1j * y[:, np.newaxis]

print(f"Grid shape: {C.shape}")
print(f"Sample: {C[0,0]}, {C[HEIGHT//2, WIDTH//2]}")


def mandelbrot(C, max_iter=100):
    Z = np.zeros_like(C)
    escape_time = np.zeros(C.shape, dtype=int)
    mask = np.ones(C.shape, dtype=bool)

    for i in range(1, max_iter + 1):
        Z[mask] = Z[mask] ** 2 + C[mask]
        escaped = mask & (np.abs(Z) > 2.0)
        escape_time[escaped] = i
        mask[escaped] = False

    return escape_time

result = mandelbrot(C=C, max_iter=MAX_ITER)

print(f"Result Shape: {result.shape}")
print(f"Min Escape Time: {result.min()}")
print(f"Max Escape Time: {result.max()}")
print(f"Points inside set: {(result == 0).sum()}")

display = result.astype(float)
display[result == 0] = np.nan

cmap = plt.cm.get_cmap('inferno')
cmap.set_bad('black')

plt.figure(figsize=(10,7))
plt.imshow(display, cmap=cmap, origin='lower', extent=(x_min, x_max, y_min, y_max))
plt.colorbar(label='Escape Time (iterations)')
plt.xlabel("Imaginary axis")
plt.tight_layout()
plt.show()
