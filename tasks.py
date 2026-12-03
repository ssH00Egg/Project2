"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # 自定义三种花的颜色（粉 / 薄荷绿 / 淡紫）
    cmap = ListedColormap(["#ff9aa2", "#b5ead7", "#c7ceea"])

    #涂背景
    ax.contourf(
        xx, yy, region,                 # 横坐标、纵坐标、每个格子的预测标签(0\1\2)
        levels=[-0.5, 0.5, 1.5, 2.5],   # 把 0/1/2 切成三段
        cmap=cmap,                       # 用上面自定义的配色
        alpha=0.5,                       # 半透明
    )

    #点散点
    ax.scatter(
        X[:, 0], X[:, 1],#X[:,0]=花瓣长度, X[:,1]=花瓣宽度, y=真实品种）
        c=y,                             # 点的颜色 = 它真实是哪种花
        cmap=cmap,
        vmin=-0.5, vmax=2.5,             # 和 contourf 的 levels 边界对齐，散点颜色才和背景一致
        edgecolor="black",
        linewidth=0.5,                   # 黑边细一点
        s=35,                            # 点的大小
    )

    #坐标轴标签（单位是厘米）
    ax.set_xlabel("petal length (cm)")
    ax.set_ylabel("petal width (cm)")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    #画三张品种的概率热力图
    for k in range(3):
        # 画第 k 类的概率（probabilities[:, :, k] 取第+k 类的二维概率面）
        cf=axes[k].contourf(
            xx,yy,probabilities[:,:,k],
            levels=np.linspace(0,1,11),
            cmap="cividis",
            vmin=0,vmax=1,#三张图统一色标
        )
        # 每张图加一条颜色条（告诉别人：这个颜色 = 多少+概率）
        plt.colorbar(cf,ax=axes[k])
        #标题写品种名
        axes[k].set_title(class_names[k])
        #坐标轴标签
        axes[k].set_xlabel("petal length (cm)")
        axes[k].set_ylabel("petal width (cm)")

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    #三个权重对应三个特征[花萼宽, 花瓣长,花瓣宽]
    w=model.coef_[0] #取出模型的权重向量
    b=model.intercept_[0] #偏置 b

    #生成花萼宽度(x1)、花瓣长度(x2)的网格
    x1=np.linspace(X[:,0].min(),X[:,0].max(),30)#在区间段均匀取30个点制造网格
    x2=np.linspace(X[:,1].min(),X[:,1].max(),30)
    X1,X2=np.meshgrid(x1,x2)#把一维的点坐标展开成二维网格
    #由平面方程 w0*x1 + w1*x2 + w2*x3 + b = 0 解出 x3（花瓣宽）
    X3=-(w[0]*X1+w[1]*X2+b)/w[2]
    #画决策面(P=0.5也就是f(x)=0)
    ax.plot_surface(X1,X2,X3,alpha=0.4,color="grey") #画一个 3D 曲面/平面
    #画散点
    cmap2 = ListedColormap(["#b5ead7", "#c7ceea"])
    ax.scatter(X[:,0],X[:,1],X[:,2],
               c=y,
               cmap=cmap2,
               edgecolor="k",
               s=30)
    #三个坐标轴标签
    ax.set_xlabel("sepal width (cm)")
    ax.set_ylabel("petal length (cm)")
    ax.set_zlabel("petal width (cm)")

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    #三个特征（花萼宽/花瓣长/花瓣宽）各取 25 个点，构成 3D 网格
    x1=np.linspace(X[:,0].min(),X[:,0].max(),25)   
    x2=np.linspace(X[:,1].min(),X[:,1].max(),25)   
    x3=np.linspace(X[:,2].min(),X[:,2].max(),25)   
    X1,X2,X3=np.meshgrid(x1,x2,x3)                 # 画三维网格（矩阵形状）
    grid=np.c_[X1.ravel(),X2.ravel(),X3.ravel()]   # ravel 展平 + 拼成 (N,3) 坐标清单
    #让模型对每个网格点预测概率，取 virginica 那一列
    proba=model.predict_proba(grid)   # 形状 (N,2)：列0=versicolor，列1=virginica
    p=proba[:,1]                      # 第 1 列virginica 的概率
    #散点图
    sc=ax.scatter(
        grid[:,0],grid[:,1],grid[:,2],
        c=p,               
        cmap="cividis",     
        vmin=0,vmax=1,     
        s=5)                
    plt.colorbar(sc,ax=ax)  # 颜色条

    ax.set_xlabel("sepal width (cm)")
    ax.set_ylabel("petal length (cm)")
    ax.set_zlabel("petal width (cm)")

# Task #4, slides 54–57 — optional hook for a saved-state extension
# 说明：Task #4 的完整实现（训练过程动画）在独立的 animation.py 文件中，
#       运行 `python animation.py` 可生成 outputs/learning_animation.gif。
#       下面的 draw_frame 只是 README 提供的可选钩子，本作业未使用它。
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
