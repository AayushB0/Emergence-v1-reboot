import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def generate_data():
    g = -9.81
    positions = []
    for _ in range(10):
        p0 = torch.rand(1) * 10
        v0 = torch.rand(1) * 2
        t = torch.arange(30).float() * 0.1
        p = p0 + v0 * t + 0.5 * g * t**2
        positions.append(p)
    return torch.stack(positions)

data = generate_data()
print(f"Data shape: {data.shape}")
