#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
// 基本参数设置
#define NX 81
#define NZ 61
#define PAD 16
#define GX (NX + 2 * PAD)//这括号得加，学到了
#define GZ (NZ + PAD)
#define N (GX * GZ)
#define NT 500
#define NS 7
#define NR 66
#define ITER 25
#define DX 20.0
#define DZ 20.0
#define DT 0.0019
#define F0 5.0
#define V0 2000.0
#define VMIN 1500.0
#define VMAX 3000.0
// 二维坐标与一维数组索引转换
#define ID(z, x) ((z) * GX + (x))
#define ROI(z, x) ID((z), (x) + PAD)
// 全局数组
static double A[N], B[N], wave[NT];
static double observed[NS][NT][NR];
static double history[NT][N], pred[NT][NR];
static int src[NS], rec[NR];
// 初始化吸收边界、震源和接收器
void setup(void)
{
    int sources[NS][2] = 
    {
        {10, 2}, {25, 2}, {40, 2}, {50, 2},{2, 15}, {2, 40}, {2, 65}
    };
    for (int k = 0; k < NS; k++)
        src[k] = ROI(sources[k][0], sources[k][1]);
    int k = 0;
    for (int z = 3; z < NZ - 2; z += 2)
        rec[k++] = ROI(z, NX - 3);
    for (int x = 3; x < NX - 2; x += 2)
        rec[k++] = ROI(NZ - 3, x);
    // 构建吸收边界
    for (int z = 0; z < GZ; z++) 
    {
        for (int x = 0; x < GX; x++) 
        {
            int i = ID(z, x);
            double dist = fmin
            (
                fmin(z, GZ - 1 - z),
                fmin(x, GX - 1 - x)
            );
            double q = fmax(0.0, (PAD - dist) / PAD);
            double sigma = 120 * q * q;
            A[i] = 1 / (1 + DT * sigma);
            B[i] = (1 - DT * sigma) * A[i];
            if (dist == 0)
                A[i] = B[i] = 0;
        }
    }
    // 构建 Ricker 子波
    for (int n = 0; n < NT; n++) 
    {
        double q = acos(-1.0) * F0 * (n * DT - 1.5 / F0);
        wave[n] = (1 - 2 * q * q) * exp(-q * q) / (DX * DZ);
    }
}

// 二维空间拉普拉斯算子
void lap(const double *p, double *out)
{
    memset(out, 0, N * sizeof(double));
    for (int z = 1; z < GZ - 1; z++) 
    {
        for (int x = 1; x < GX - 1; x++)
         {
            int i = ID(z, x);
            out[i] =(p[i - 1] + p[i + 1] - 2 * p[i]) / (DX * DX)+ (p[i - GX] + p[i + GX] - 2 * p[i]) / (DZ * DZ);
        }
    }
}

// 正演波场计算
void forward(const double *v, int s, double data[NT][NR], int save)
{
    static double p[3][N], rhs[N], c[N];
    memset(p, 0, sizeof(p));
    double *prev = p[0];
    double *now  = p[1];
    double *next = p[2];
    for (int i = 0; i < N; i++)
        c[i] = DT * DT * v[i] * v[i];
    for (int n = 0; n < NT; n++) 
    {
        if (save)
            memcpy(history[n], now, N * sizeof(double));
        // 计算拉普拉斯并加入震源
        lap(now, rhs);
        rhs[src[s]] += wave[n];
        // 更新波场
        for (int i = 0; i < N; i++)
            next[i] = A[i] * (2 * now[i] + c[i] * rhs[i])- B[i] * prev[i];
        // 记录接收器数据
        for (int r = 0; r < NR; r++)
            data[n][r] = next[rec[r]];
        // 更新时间层
        double *tmp = prev;
        prev = now;
        now  = next;
        next = tmp;
    }
}

// 伴随波场与速度梯度计算
void adjoint_gradient(const double *v, int s, double *g)
{
    static double adj_next[N], adj_now[N];
    static double lam[N], rhs[N], c[N];
    static double w[N], lw[N];
    memset(adj_next, 0, sizeof(adj_next));
    memset(adj_now, 0, sizeof(adj_now));
    for (int i = 0; i < N; i++)
        c[i] = DT * DT * v[i] * v[i];
    for (int n = NT - 1; n >= 0; n--)
     {
        // 注入数据残差
        for (int r = 0; r < NR; r++)
            adj_next[rec[r]] += pred[n][r];
        // 计算中间伴随变量
        for (int i = 0; i < N; i++) 
        {
            lam[i] = A[i] * adj_next[i];
            w[i] = c[i] * lam[i];
        }
        // 恢复正演波场信息
        lap(history[n], rhs);
        rhs[src[s]] += wave[n];
        lap(w, lw);
        for (int i = 0; i < N; i++) 
        {
            g[i] += 2 * DT * DT * v[i] * rhs[i] * lam[i];
            double old = adj_next[i];
            adj_next[i] = adj_now[i] + 2 * lam[i] + lw[i];
            adj_now[i] = -B[i] * old;
        }
    }
}

// 目标函数与多炮梯度计算
double objective(const double *v, int shots, double *g)
{
    double loss = 0;
    if (g)
        memset(g, 0, N * sizeof(double));
    for (int s = 0; s < shots; s++) {
        // 正演计算
        forward(v, s, pred, g != NULL);
        // 计算数据残差与目标函数
        for (int n = 0; n < NT; n++)
        {
            for (int r = 0; r < NR; r++) 
            {
                pred[n][r] -= observed[s][n][r];
                loss += 0.5 * pred[n][r] * pred[n][r];
            }
        }
        // 计算伴随梯度
        if (g)
            adjoint_gradient(v, s, g);
    }
    // 扩展边界不参与反演
    if (g) 
    {
        for (int z = 0; z < GZ; z++) 
        {
            for (int x = 0; x < GX; x++) 
            {
                if (z < PAD || z >= PAD + NZ ||
                    x < PAD || x >= PAD + NX)
                    g[ID(z, x)] = 0;
            }
        }
    }
    return loss;
}

// 计算数组最大绝对值
double maxabs(const double *a, int n)
{
    double m = 0;
    for (int i = 0; i < n; i++) 
    {
        if (!isfinite(a[i]))
            return NAN;
        m = fmax(m, fabs(a[i]));
    }
    return m;
}

// 有限差分梯度检验
void check_gradient(const double *v)
{
    static double g[N], d[N], trial[N];
    objective(v, 1, g);
    double norm = maxabs(g, N);
    double eps = 0.5;
    double ana = 0;
    if (!isfinite(norm) || norm < 1e-30)
        exit(EXIT_FAILURE);
    // 构造扰动方向与伴随方向导数
    for (int i = 0; i < N; i++) {
        d[i] = g[i] / norm;
        ana += g[i] * d[i];
        trial[i] = v[i] + eps * d[i];
    }
    double plus = objective(trial, 1, NULL);
    // 负向扰动
    for (int i = 0; i < N; i++)
        trial[i] = v[i] - eps * d[i];
    double minus = objective(trial, 1, NULL);
    // 中心差分方向导数
    double num = (plus - minus) / (2 * eps);
    double err = fabs(ana - num) / fmax(fmax(fabs(ana), fabs(num)), 1e-30);
    printf("\n========== Gradient Check ==========\n");
    printf("Adjoint derivative : %.8e\n", ana);
    printf("FD derivative      : %.8e\n", num);
    printf("Relative error     : %.3e\n", err);
    printf("====================================\n\n");
    if (!isfinite(err) || err > 1e-3)
        exit(EXIT_FAILURE);
}

// 高斯梯度平滑
int reflect(int i, int n)
{
    return i < 0 ? -i - 1 : i >= n ? 2 * n - i - 1 : i;
}

void smooth(const double *g, double *d)
{
    static double tmp[NZ][NX];
    double w[11], sum = 0;
    // 构建一维高斯核，sigma = 1.3
    for (int k = -5; k <= 5; k++) 
    {
        w[k + 5] = exp(-0.5 * k * k / (1.3 * 1.3));
        sum += w[k + 5];
    }

    for (int k = 0; k < 11; k++)
        w[k] /= sum;
    // 深度方向平滑
    for (int z = 0; z < NZ; z++) 
    {
        for (int x = 0; x < NX; x++) 
        {
            tmp[z][x] = 0;
            for (int k = -5; k <= 5; k++)
                tmp[z][x] += w[k + 5] * g[ROI(reflect(z + k, NZ), x)];
        }
    }
    // 水平方向平滑，并构建负梯度方向
    for (int z = 0; z < NZ; z++) 
    {
        for (int x = 0; x < NX; x++) 
        {
            double val = 0;
            for (int k = -5; k <= 5; k++)
                val += w[k + 5] * tmp[z][reflect(x + k, NX)];
            d[z * NX + x] = -val;
        }
    }
}

// 保存速度模型
void save_model(const char *name, const double *v)
{
    FILE *fp = fopen(name, "w");
    if (!fp) 
    {
        perror(name);
        exit(EXIT_FAILURE);
    }
    for (int z = 0; z < NZ; z++)
        for (int x = 0; x < NX; x++)
            fprintf(fp, "%.12g%c", v[ROI(z, x)],
                    x == NX - 1 ? '\n' : ',');
    fclose(fp);
}

// FWI 迭代反演
void invert(double *v)
{
    static double g[N], d[NZ * NX], trial[N];
    FILE *fp = fopen("loss.csv", "w");
    if (!fp)
        exit(EXIT_FAILURE);
    double loss0 = objective(v, NS, NULL);
    fprintf(fp, "%.17g\n", loss0);
    for (int it = 1; it <= ITER; it++) 
    {
        // 计算梯度并平滑
        double loss = objective(v, NS, g);
        smooth(g, d);
        // 更新方向归一化
        double norm = maxabs(d, NZ * NX);
        if (!isfinite(norm) || norm < 1e-30)
            break;
        for (int i = 0; i < NZ * NX; i++)
            d[i] /= norm;
        double step = 100.0;
        double new_loss = NAN;
        int accepted = 0;
        // 回溯线搜索
        for (int k = 0; k < 12; k++, step *= 0.5)
        {
            memcpy(trial, v, N * sizeof(double));
            for (int z = 0; z < NZ; z++) 
            {
                for (int x = 0; x < NX; x++) 
                {
                    int i = ROI(z, x);
                    trial[i] = fmax(VMIN, fmin(VMAX, v[i] + step * d[z * NX + x]));
                }
            }
            new_loss = objective(trial, NS, NULL);
            if (isfinite(new_loss) && new_loss < loss)
            {
                accepted = 1;
                break;
            }
        }
        if (!accepted) 
        {
            printf("No descending step found.\n");
            break;
        }
        // 正式更新速度模型
        memcpy(v, trial, N * sizeof(double));
        fprintf(fp, "%.17g\n", new_loss);
        printf("Iteration %03d | Loss %.6e | Step %.3f\n",it, new_loss, step);
        // 每五轮保存一次反演模型
        if (it % 5 == 0 || it == ITER) 
        {
            char name[64];
            snprintf(name, sizeof(name),
                     "velocity_iter_%03d.csv", it);
            save_model(name, v);
        }
    }
    fclose(fp);
}

// 计算速度模型 RMSE
double rmse(const double *v, const double *truth)
{
    double sum = 0;
    for (int z = 0; z < NZ; z++) 
    {
        for (int x = 0; x < NX; x++) 
        {
            int i = ROI(z, x);
            double e = v[i] - truth[i];
            sum += e * e;
        }
    }
    return sqrt(sum / (NZ * NX));
}

// 主程序
int main(void)
{
    static double v[N], truth[N];
    // 有限差分稳定性检验
    if (DT * VMAX * sqrt(1 / (DX * DX) + 1 / (DZ * DZ)) >= 1)
        return EXIT_FAILURE;
    setup();
    // 构建初始速度模型
    for (int i = 0; i < N; i++)
        v[i] = truth[i] = V0;
    // 构建真实速度模型
    for (int z = 0; z < NZ; z++) 
    {
        for (int x = 0; x < NX; x++) 
        {
            double a = (x - 28) / 9.0;
            double b = (z - 25) / 9.0;
            double c = (x - 56) / 10.0;
            double d = (z - 37) / 8.0;
            truth[ROI(z, x)] += 350 * exp(-a * a - b * b) - 300 * exp(-c * c - d * d);
        }
    }
    // 保存初始模型与真实模型
    save_model("initial_velocity.csv", v);
    save_model("true_velocity.csv", truth);
    // 生成观测数据
    printf("Generating observed data...\n");
    for (int s = 0; s < NS; s++)
        forward(truth, s, observed[s], 0);
    // 梯度检验
    check_gradient(v);
    printf("Initial RMSE: %.2f m/s\n", rmse(v, truth));
    // FWI 反演
    printf("Starting FWI...\n");
    invert(v);
    // 保存最终反演结果
    save_model("inverted_velocity.csv", v);
    printf("Final RMSE: %.2f m/s\n", rmse(v, truth));
    return 0;
}