import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

#基本的参数设置
NX = 81; NZ = 61
DX = 20.0; DZ = 20.0
DT = 0.0019; NT = 500
F0 = 5.0
V0 = 2000; VMIN = 1500; VMAX = 3000
PAD = 16
SHAPE = (NZ + PAD, NX + 2 * PAD)
ROI = (slice(0, NZ), slice(PAD, PAD + NX))
assert DT * VMAX * np.sqrt( DX**-2 + DZ**-2) < 1, "有限差分不满足稳定性条件"

#二维空间拉普拉斯算子
def lap(p):
    out = np.zeros_like(p)
    out[1:-1, 1:-1] = ((p[1:-1, 2:] + p[1:-1, :-2] - 2 * p[1:-1, 1:-1]) / DX**2 +  (p[2:, 1:-1] + p[:-2, 1:-1] - 2 * p[1:-1, 1:-1]) / DZ**2)
    return out

#构建吸收边界
def damping():
    z,x = np.indices(SHAPE)
    dist = np.minimum(np.minimum(z, SHAPE[0] - 1 - z),np.minimum(x, SHAPE[1] - 1 - x))
    sigma = 120 * np.maximum(0.0, (PAD - dist) / PAD)**2
    a = 1 / (1 + DT * sigma)
    b = (1 - DT * sigma) / (1 + DT * sigma)
    for arr in (a, b):
        arr[[0, -1], :] = 0
        arr[:, [0, -1]] = 0
    return a, b
A,B = damping()

#Ricker子波
t = np.arange(NT) * DT
q = np.pi * F0 * (t - 1.5 / F0)
WAVELET = ((1 - 2 * q**2) * np.exp(-q**2)) / (DX * DZ)
#设置震源和检波器
SOURCES = ([(z, 2) for z in (10, 25, 40, 50)] + [(2, x) for x in (15, 40, 65)])
receivers = ([(z, NX - 3) for z in range(3, NZ - 2, 2)]+ [(NZ - 3, x) for x in range(3, NX - 2, 2)])
RZ, RX = (np.array(receivers) + PAD).T

#正演波场计算
def forward(v, source, save=False):
    sz, sx = np.array(source) + PAD
    prev = np.zeros_like(v)
    now = np.zeros_like(v)
    data = np.empty((NT, len(RZ)))
    history = (np.empty((NT, *SHAPE))if save else None)
    c = DT**2 * v**2
    for n in range(NT):
        if save:
            history[n] = now
        rhs = lap(now)
        rhs[sz, sx] += WAVELET[n]
        nxt = A * (2 * now + c * rhs) - B * prev
        data[n] = nxt[RZ, RX]
        prev, now = now, nxt
    return data, history

# 伴随波场与速度梯度计算
def adjoint_gradient(v, source, history, residual):
    sz, sx = np.array(source) + PAD
    g = np.zeros_like(v)
    adj_next = np.zeros_like(v)
    adj_now = np.zeros_like(v)
    c = DT**2 * v**2
    # 从最后一个时间步向前反向传播
    for n in range(NT - 1, -1, -1):
        np.add.at(adj_next,(RZ, RX),residual[n])
        lam = A * adj_next
        rhs = lap(history[n])
        rhs[sz, sx] += WAVELET[n]
        g += 2 * DT**2 * v * rhs * lam
        adj_next, adj_now = (adj_now + 2 * lam + lap(c * lam),-B * adj_next)
    return g

# 目标函数及多炮梯度
def objective(v,observed,need_grad=False,sources=SOURCES):
    loss = 0.0
    g = (np.zeros_like(v) if need_grad else None)
    for source, obs in zip(sources, observed):
        pred, history = forward(v,source,save=need_grad)# 正演计算
        r = pred - obs# 波形残差
        loss += 0.5 * np.sum(r * r) # L2损失函数
        if need_grad:# 计算伴随梯度
            g += adjoint_gradient(v,source,history,r)
    # 吸收边界区域不参与反演
    if need_grad:
        masked = np.zeros_like(g)
        masked[ROI] = g[ROI]
        g = masked
    return loss, g

# 有限差分梯度检验
def check_gradient(v, observed):
    _, g = objective(v,observed[:1],need_grad=True,sources=SOURCES[:1])
    d = g / max(np.max(np.abs(g)),1e-30)# 构造模型扰动方向
    eps = 0.5
    ana = np.sum(g * d)# 伴随状态法计算的方向导数
    # 有限差分计算的方向导数
    loss_plus = objective(v + eps * d,observed[:1],sources=SOURCES[:1])[0]
    loss_minus = objective(v - eps * d,observed[:1],sources=SOURCES[:1])[0]
    num = (loss_plus - loss_minus) / (2 * eps)
    # 计算相对误差
    err = abs(ana - num) / max(abs(ana),abs(num),1e-30)
    print("\n========== Gradient Check ==========")
    print(f"Adjoint derivative : {ana:.8e}")
    print(f"FD derivative      : {num:.8e}")
    print(f"Relative error     : {err:.3e}")
    print("====================================\n")
    if err > 1e-3:
        raise RuntimeError("Gradient check failed")

#FWI迭代反演
def invert(v, observed, iterations, outdir):
    loss0 = objective(v, observed)[0]
    losses = [loss0]
    snapshots = {0: v[ROI].copy()}
    for it in range(1, iterations + 1):
        loss, g = objective(v,observed,need_grad=True)
        d = -gaussian_filter(g[ROI],sigma=1.3)
        norm = np.max(np.abs(d))
        if norm < 1e-30:
            print("Gradient is too small.")
            break
        d /= norm
        step = 100.0
        # 回溯线搜索，防止陷入局部极值
        for _ in range(12):
            trial = v.copy()
            trial[ROI] = np.clip(v[ROI] + step * d,VMIN,VMAX)
            new_loss = objective(trial,observed)[0]
            if np.isfinite(new_loss) and new_loss < loss:
                break
            step *= 0.5
        else:
            print("No descending step found.")
            break
        v = trial
        losses.append(new_loss)
        if it % 5 == 0 or it == iterations:
            snapshots[it] = v[ROI].copy()
            np.save(outdir / f"velocity_iter_{it:03d}.npy",v[ROI])
        print(
            f"Iteration {it:03d} | "
            f"Loss: {new_loss:.6e} | "
            f"Normalized loss: {new_loss / loss0:.6f} | "
            f"Step: {step:.3f} m/s"
        )
    snapshots[len(losses) - 1] = v[ROI].copy()
    return v, np.array(losses), snapshots

# 绘制反演结果
def plot_results(true,initial,final,losses,snapshots,outdir,show=True):
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.size"] = 12
    extent = [0,(NX - 1) * DX / 1000,(NZ - 1) * DZ / 1000,0]
    # 图1：真实模型、初始模型与反演模型
    fig, axs = plt.subplots(1, 3,figsize=(13, 4),constrained_layout=True)
    models = [true, initial, final]
    titles = ["(a) True velocity","(b) Initial velocity","(c) Inverted velocity"]
    for ax, model, title in zip(axs, models, titles):
        im = ax.imshow(model[ROI],extent=extent,cmap="viridis",vmin=1600,vmax=2400,aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Depth (km)")
    fig.colorbar(im,ax=axs,label="Velocity (m/s)",shrink=0.8)
    fig.savefig(outdir / "velocity_comparison.png",dpi=300,bbox_inches="tight")
    # 图2：损失函数收敛曲线
    fig2, ax = plt.subplots(figsize=(7, 4.5),constrained_layout=True)
    ax.semilogy(np.arange(len(losses)),losses / losses[0],"o-",linewidth=1.8,markersize=4)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized loss")
    ax.set_title("FWI convergence")
    ax.grid(True,linestyle="--",alpha=0.3)
    fig2.savefig(outdir / "loss.png",dpi=300,bbox_inches="tight")
    # 图3：不同迭代轮次的反演结果
    n = len(snapshots)
    rows = (n + 2) // 3
    fig3, axs = plt.subplots(rows,3,figsize=(12, 3.5 * rows),squeeze=False,constrained_layout=True)
    for ax, (it, model) in zip(axs.flat,snapshots.items()):
        im = ax.imshow(model,extent=extent,cmap="viridis",vmin=1600,vmax=2400,aspect="equal")
        ax.set_title(f"Iteration {it}")
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Depth (km)")
    # 隐藏多余子图
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig3.colorbar(im,ax=list(axs.flat)[:n],label="Velocity (m/s)",shrink=0.75)
    fig3.savefig(outdir / "iterations.png",dpi=300,bbox_inches="tight")
    if show:
        plt.show()
    plt.close("all")

# 主程序
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations",type=int,default=25)
    parser.add_argument("--no-show",action="store_true")
    parser.add_argument("--outdir",default="fwi_results")
    args = parser.parse_args()
    # 创建结果文件夹
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True,exist_ok=True)
    initial = np.full(SHAPE,V0,dtype=np.float64) # 构建初始速度模型
    z, x = np.indices((NZ, NX)) # 构建真实速度模型
    true = initial.copy()
    high_velocity = 350 * np.exp(-((x - 28) / 9)**2-((z - 25) / 9)**2) # 高速异常体
    low_velocity = -300 * np.exp(-((x - 56) / 10)**2-((z - 37) / 8)**2)# 低速异常体
    true[ROI] += high_velocity + low_velocity
    # 利用真实模型生成观测数据
    print("Generating observed seismic data...")
    observed = [forward(true, source)[0]for source in SOURCES]
    # 进行梯度检验
    check_gradient(initial,observed)
    # 开始FWI反演
    print("Starting full waveform inversion...\n")
    final, losses, snapshots = invert(initial.copy(),observed,args.iterations,outdir)
    # 保存反演数据
    np.save(outdir / "true_velocity.npy",true[ROI])
    np.save(outdir / "initial_velocity.npy",initial[ROI])
    np.save(outdir / "inverted_velocity.npy",final[ROI])
    np.save(outdir / "observed.npy",np.stack(observed))
    np.save(outdir / "loss.npy",losses)
    # 计算速度模型RMSE
    initial_rmse = np.sqrt(np.mean((initial[ROI] - true[ROI])**2))
    final_rmse = np.sqrt(np.mean((final[ROI] - true[ROI])**2))
    print("\n========== FWI Results ==========")
    print(f"Initial RMSE: {initial_rmse:.2f} m/s")
    print(f"Final RMSE:   {final_rmse:.2f} m/s")
    print("=================================")
    # 绘制反演结果
    plot_results(true,initial,final,losses,snapshots,outdir,show=not args.no_show)
if __name__ == "__main__":
    main()
