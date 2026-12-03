"""生成训练过程的关键帧拼接图（用于报告里静态展示动画）。

从 301 个 epoch 里抽 4 个关键帧（epoch 0/50/150/300），
并排画在一张图上，展示决策边界如何一步步学会。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 加载保存的状态，重建 scaler 和网格（和 animation.py 一致）
states = np.load("data/learning_states.npz")
weights = states["weights"]; biases = states["biases"]

iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
train, _ = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])
xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
grid = np.c_[xx.ravel(), yy.ravel()]
grid_scaled = scaler.transform(grid)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z); return e / e.sum(axis=1, keepdims=True)

cmap = ListedColormap(["#ff9aa2", "#b5ead7", "#c7ceea"])

frames = [0, 50, 150, 300]
fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
for i, e in enumerate(frames):
    ax = axes[i]
    probs = softmax(grid_scaled @ weights[e] + biases[e])
    pred = probs.argmax(1).reshape(xx.shape)
    ax.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.6)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, vmin=-0.5, vmax=2.5,
               edgecolor="black", linewidth=0.3, s=15)
    ax.set_title(f"epoch {e}")
    ax.set_xlabel("petal length (cm)")
    ax.set_ylabel("petal width (cm)")

fig.savefig("report/figs/training_progress.png", dpi=130)
print("SAVED report/figs/training_progress.png")
