"""Task #4: 训练过程动画 —— 展示分类边界如何一步步学会。

用 learning_states.npz 里保存的 301 个 epoch 的权重/偏置，
逐帧画出当时的决策区域和准确率曲线，合成成 gif 动画。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- 1. 加载保存的模型状态（301 个 epoch 的权重和偏置）----
states = np.load("data/learning_states.npz")
weights = states["weights"]          # (301, 2, 3)：2 特征 -> 3 类
biases = states["biases"]            # (301, 3)
hist = np.loadtxt("data/learning_history.csv", delimiter=",", skiprows=1)
epochs = hist[:, 0]                  # 第 0 列 epoch
train_acc = hist[:, 1]               # 第 1 列训练准确率
val_acc = hist[:, 2]                 # 第 2 列验证准确率

# ---- 2. 重建 scaler 和网格（和 main.py 完全一致）----
iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
train, _ = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])

xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
grid = np.c_[xx.ravel(), yy.ravel()]
grid_scaled = scaler.transform(grid)   # 权重是标准化后的，所以网格也要标准化

# ---- 3. softmax（把 logits 变成概率）----
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)      # 减去最大值，防止数值溢出
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

# ---- 4. 马卡龙配色（和 Task #1 决策区域保持一致）----
cmap = ListedColormap(["#ff9aa2", "#b5ead7", "#c7ceea"])

# ---- 5. 画布：左图=决策区域，右图=准确率曲线 ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")

# ---- 6. 每帧的绘制函数（FuncAnimation 会反复调用它）----
def update(e):
    # —— 左图：第 e 个 epoch 的决策区域 ——
    ax1.clear()
    W = weights[e]
    b = biases[e]
    probs = softmax(grid_scaled @ W + b)              # 线性变换 + softmax
    pred = probs.argmax(1).reshape(xx.shape)          # 取概率最大的类，还原成网格形状

    ax1.contourf(xx, yy, pred, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap, alpha=0.6)
    ax1.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, vmin=-0.5, vmax=2.5,
                edgecolor="black", linewidth=0.5, s=30)
    ax1.set_xlabel("petal length (cm)")
    ax1.set_ylabel("petal width (cm)")
    ax1.set_title(f"epoch {int(epochs[e])}  decision regions")

    # —— 右图：前 e 个 epoch 的准确率曲线 ——
    ax2.clear()
    ax2.plot(epochs[: e + 1], train_acc[: e + 1], label="train", color="#4C72B0")
    ax2.plot(epochs[: e + 1], val_acc[: e + 1], label="validation", color="#DD8452")
    ax2.set_xlim(0, epochs[-1])
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy")
    ax2.legend(loc="lower right")
    ax2.set_title("accuracy during training")
    ax2.grid(alpha=0.3)

# ---- 7. 合成动画并保存 ----
anim = FuncAnimation(fig, update, frames=len(weights), interval=50)
anim.save("outputs/learning_animation.gif", writer="pillow", fps=15, dpi=90)
print("SAVED outputs/learning_animation.gif")
print("frames:", len(weights), " fps: 15")
