import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata, RectBivariateSpline
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Yu Gothic"
# ===============================
# 0. パラメータ
# ===============================
cells = 20
N_points = 512   # 格子線のサンプリング数
scale_vec = 1.0  # ベクトル可視化のスケール

#1と2 vx,vyの引数関数して，独立したpythonのスクリプトファイルを生成する
#githubを使って共同研究する
#サンプリング点数H×Wで合わせる
#任意のサイズのデータを作る

# ===============================
# 1. 歪みベクトル場 (a→b) 読み込み
# ===============================
vx = np.loadtxt("mikami_right_vx.csv", delimiter=",")
vy = np.loadtxt("mikami_right_vy.csv", delimiter=",")
H, W = vx.shape

x = np.arange(W)
y = np.arange(H)
xx, yy = np.meshgrid(x, y)

spl_vx = RectBivariateSpline(y, x, vx, kx=3, ky=3)
spl_vy = RectBivariateSpline(y, x, vy, kx=3, ky=3)

# ===============================
# 2. 補正ベクトル場 (b→a) を作る
# ===============================
x_b = xx + vx
y_b = yy + vy

x_pos_corr, y_pos_corr = [], []
vx_corr_list, vy_corr_list = [], []

for i in range(H):
    for j in range(W):
        xb = x_b[i, j]
        yb = y_b[i, j]

        if 0 <= xb < W and 0 <= yb < H:
            x_pos_corr.append(xb)
            y_pos_corr.append(yb)
            vx_corr_list.append(j - xb)
            vy_corr_list.append(i - yb)

x_pos_corr = np.array(x_pos_corr)
y_pos_corr = np.array(y_pos_corr)
vx_corr_list = np.array(vx_corr_list)
vy_corr_list = np.array(vy_corr_list)

# b座標上での規則格子に補間
grid_x, grid_y = np.meshgrid(x, y)

vx_corr_grid = griddata(
    np.column_stack([x_pos_corr, y_pos_corr]),
    vx_corr_list,
    (grid_x, grid_y),
    method="cubic", fill_value=0.0
)

vy_corr_grid = griddata(
    np.column_stack([x_pos_corr, y_pos_corr]),
    vy_corr_list,
    (grid_x, grid_y),
    method="cubic", fill_value=0.0
)

spl_vx_corr = RectBivariateSpline(y, x, vx_corr_grid, kx=3, ky=3)
spl_vy_corr = RectBivariateSpline(y, x, vy_corr_grid, kx=3, ky=3)

# ===============================
# 3. 格子線生成関数
# ===============================
def generate_grid_lines(transform=None):
    """
    transform: None or 関数(x,y)->(x',y')
    """
    lines_h = []
    lines_v = []
    grid_pos = np.linspace(0, W-1, cells+1)

    # 水平線
    for gy in grid_pos:
        xs, ys = [], []
        for gx in np.linspace(0, W-1, N_points):
            if transform:
                gx, gy2 = transform(gx, gy)
            else:
                gy2 = gy
            xs.append(gx)
            ys.append(gy2)
        lines_h.append((np.array(xs), np.array(ys)))

    # 垂直線
    for gx in grid_pos:
        xs, ys = [], []
        for gy in np.linspace(0, H-1, N_points):
            if transform:
                gx2, gy = transform(gx, gy)
            else:
                gx2 = gx
            xs.append(gx2)
            ys.append(gy)
        lines_v.append((np.array(xs), np.array(ys)))

    return lines_h, lines_v

# ===============================
# 4. 各種変換
# ===============================

# 歪み (a→b)
def distort(x, y):
    dx = float(spl_vx(y, x))
    dy = float(spl_vy(y, x))
    return x + dx, y + dy

# 補正 (b→a)
def correct(x, y):
    dx = float(spl_vx_corr(y, x))
    dy = float(spl_vy_corr(y, x))
    return x + dx, y + dy

# 補正 → 歪み
def correct_then_distort(x, y):
    x1, y1 = correct(x, y)
    if 0 <= x1 < W and 0 <= y1 < H:
        return distort(x1, y1)
    return x1, y1

# ===============================
# 5. 各種データ生成
# ===============================
lines_orig_h, lines_orig_v = generate_grid_lines()
lines_dist_h, lines_dist_v = generate_grid_lines(distort)
lines_corr_h, lines_corr_v = generate_grid_lines(correct)
lines_redist_h, lines_redist_v = generate_grid_lines(correct_then_distort)

# ===============================
# 6. 描画
# ===============================
fig, axes = plt.subplots(3, 2, figsize=(10, 12))

def draw_lines(ax, lines_h, lines_v, color):
    for xs, ys in lines_h:
        ax.plot(xs, ys, color=color, linewidth=1)
    for xs, ys in lines_v:
        ax.plot(xs, ys, color=color, linewidth=1)
    ax.invert_yaxis()
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect('equal')
   

# ① 元画像
draw_lines(axes[0,0], lines_orig_h, lines_orig_v, "black")
axes[0,0].set_title("① 元画像（等間隔格子）")

# ② 歪みベクトル場
step = 1
axes[0,1].quiver(
    xx[::step, ::step], yy[::step, ::step],
    vx[::step, ::step]*scale_vec,
    vy[::step, ::step]*scale_vec,
    angles='xy', scale_units='xy', scale=1
)
axes[0,1].invert_yaxis()
axes[0,1].set_aspect('equal')
axes[0,1].set_xlim(0, W)
axes[0,1].set_ylim(H, 0)
axes[0,1].set_title("② 歪みベクトル場 (a→b)")

# ③ 歪み格子画像
draw_lines(axes[1,0], lines_dist_h, lines_dist_v, "red")
axes[1,0].set_title("③ 歪み画像")

# ④ 補正ベクトル場
axes[1,1].quiver(
    x_pos_corr[::step], y_pos_corr[::step],
    vx_corr_list[::step]*scale_vec,
    vy_corr_list[::step]*scale_vec,
    angles='xy', scale_units='xy', scale=1
)
axes[1,1].invert_yaxis()
axes[1,1].set_aspect('equal')
axes[1,1].set_xlim(0, W)
axes[1,1].set_ylim(H, 0)

axes[1,1].set_title("④ 歪み補正ベクトル場 (b→a)")

# ⑤ 歪み補正画像
draw_lines(axes[2,0], lines_corr_h, lines_corr_v, "green")
axes[2,0].set_title("⑤ 歪み補正画像")

# ⑥ 補正格子に歪みを再適用
draw_lines(axes[2,1], lines_redist_h, lines_redist_v, "magenta")
axes[2,1].set_title("⑥ 補正画像に歪みを再適用")

plt.tight_layout()
plt.show()
