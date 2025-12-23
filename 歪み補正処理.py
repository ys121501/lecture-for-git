import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata, RectBivariateSpline


plt.rcParams["font.family"] = "Yu Gothic"

# ===============================
# パラメータ（表示用）
# ===============================
cells = 20         # 格子を cells×cells に分割（線は cells+1 本ずつ）
N_points = 512     # 1本の格子線を何点でサンプリングするか（滑らかさ）
scale_vec = 1.0    # quiver（矢印）の表示スケール


# ===============================
# 1+2. 歪み(a→b) と 補正(b→a) をまとめて作る
# ===============================
def build_distort_and_correct_fields(vx, vy):
    """
    目的：
      入力の歪みベクトル場 vx, vy（a→b）から、
      補正ベクトル場（b→a）を作って、どちらもスプラインとして評価できる状態にする。

    入力：
      vx, vy : shape(H, W)
        格子点 a=(x,y) から b=(x+vx, y+vy) へ移す「歪みベクトル場」

    出力：
      (H, W, x, y, xx, yy,
       spl_vx, spl_vy,
       spl_vx_corr, spl_vy_corr,
       x_pos_corr, y_pos_corr,
       vx_corr_list, vy_corr_list)
    """
    # vx, vy を float 配列に統一
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)

    # 画像サイズ
    H, W = vx.shape

    # a座標（元の格子）: x=0..W-1, y=0..H-1
    x = np.arange(W)
    y = np.arange(H)

    # 各格子点の座標配列（整数格子）
    xx, yy = np.meshgrid(x, y)

    # -------------------------------
    # (1) 歪み (a→b) をスプライン化
    # -------------------------------
    # spl_vx(y, x), spl_vy(y, x) で任意座標における vx, vy を連続的に評価できる
    spl_vx = RectBivariateSpline(y, x, vx, kx=3, ky=3)
    spl_vy = RectBivariateSpline(y, x, vy, kx=3, ky=3)

    # -------------------------------
    # (2) 補正 (b→a) を作る
    # -------------------------------
    # forward写像：各 a格子点が、b座標のどこに行くか
    x_b = xx + vx
    y_b = yy + vy

    # b座標が画像内に収まる点だけ採用（範囲外は捨てる）
    mask = (0 <= x_b) & (x_b < W) & (0 <= y_b) & (y_b < H)

    # b座標上の点群（対応先）
    x_pos_corr = x_b[mask].ravel()
    y_pos_corr = y_b[mask].ravel()

    # その点群に対応する「元の a格子点（整数）」を取り出す
    # ここで jj, ii は元の a座標（整数格子点）
    jj = xx[mask].ravel()
    ii = yy[mask].ravel()

    # b→a の補正ベクトル（b にこれを足すと a に戻る）
    # 例：a=(j,i) が b=(xb,yb) に行くなら、bに (j-xb, i-yb) を足すと a に戻る
    vx_corr_list = jj - x_pos_corr
    vy_corr_list = ii - y_pos_corr

    # b座標上の規則格子（H×W）を作って、点群データを補間して埋める
    grid_x, grid_y = np.meshgrid(x, y)

    # (x_pos_corr, y_pos_corr) の点群にある補正ベクトルを、規則格子へ補間
    # cubic：滑らか、ただし端で NaN が出ることがある
    vx_corr_grid = griddata(
        np.column_stack([x_pos_corr, y_pos_corr]),
        vx_corr_list,
        (grid_x, grid_y),
        method="cubic",
        fill_value=0.0
    )
    vy_corr_grid = griddata(
        np.column_stack([x_pos_corr, y_pos_corr]),
        vy_corr_list,
        (grid_x, grid_y),
        method="cubic",
        fill_value=0.0
    )

    # NaN が出た場所は 0 で埋める（端や点が足りない場所の保険）
    vx_corr_grid = np.nan_to_num(vx_corr_grid)
    vy_corr_grid = np.nan_to_num(vy_corr_grid)

    # 補正ベクトル場もスプライン化（任意座標で連続評価できる）
    spl_vx_corr = RectBivariateSpline(y, x, vx_corr_grid, kx=3, ky=3)
    spl_vy_corr = RectBivariateSpline(y, x, vy_corr_grid, kx=3, ky=3)

    return (
        H, W, x, y, xx, yy,
        spl_vx, spl_vy,
        spl_vx_corr, spl_vy_corr,
        x_pos_corr, y_pos_corr,
        vx_corr_list, vy_corr_list,
        
        #64×64上に格子状に歪み補正ベクトル場配置
        vx_corr_grid,vy_corr_grid
    )


# ===============================
# 格子線生成（可視化用）
# ===============================
def generate_grid_lines(W, H, cells, N_points, transform=None):
    """
    等間隔格子線を作り、transform があれば変換後の座標を返す

    transform:
      None       : (x,y) をそのまま使う（元格子）
      function   : (x,y)->(x',y') で座標変換する（歪み/補正など）
    """
    lines_h, lines_v = [], []

    # cells 分割なので線は cells+1 本
    gx_pos = np.linspace(0, W - 1, cells + 1)
    gy_pos = np.linspace(0, H - 1, cells + 1)

    # 水平線：y固定、xを動かす
    for gy in gy_pos:
        xs, ys = [], []
        for gx in np.linspace(0, W - 1, N_points):
            if transform:
                x2, y2 = transform(gx, gy)
            else:
                x2, y2 = gx, gy
            xs.append(x2); ys.append(y2)
        lines_h.append((np.array(xs), np.array(ys)))

    # 垂直線：x固定、yを動かす
    for gx in gx_pos:
        xs, ys = [], []
        for gy in np.linspace(0, H - 1, N_points):
            if transform:
                x2, y2 = transform(gx, gy)
            else:
                x2, y2 = gx, gy
            xs.append(x2); ys.append(y2)
        lines_v.append((np.array(xs), np.array(ys)))

    return lines_h, lines_v


# ===============================
# メイン
# ===============================
if __name__ == "__main__":
    # ---------------------------------
    # 入力：歪みベクトル場 (a→b)
    # ---------------------------------
    vx = np.loadtxt("mikami_right_vx.csv", delimiter=",")
    vy = np.loadtxt("mikami_right_vy.csv", delimiter=",")

    # ★ここで (1) 歪み spline と (2) 補正 spline を作る（distort/correct より前が必須）
    (H, W, x, y, xx, yy,
     spl_vx, spl_vy,
     spl_vx_corr, spl_vy_corr,
     x_pos_corr, y_pos_corr,
     vx_corr_list, vy_corr_list) = build_distort_and_correct_fields(vx, vy)

    # ---------------------------------
    # 変換関数
    # ---------------------------------
    # distort: a→b（入力 vx,vy の変換）
    def distort(x_, y_):
        dx = float(spl_vx(y_, x_))
        dy = float(spl_vy(y_, x_))
        return x_ + dx, y_ + dy

    # correct: b→a（補正ベクトル場の変換）
    def correct(x_, y_):
        dx = float(spl_vx_corr(y_, x_))
        dy = float(spl_vy_corr(y_, x_))
        return x_ + dx, y_ + dy

    # correct→distort をかけて、合成が元に戻るかの確認用
    def correct_then_distort(x_, y_):
        x1, y1 = correct(x_, y_)
        if 0 <= x1 < W and 0 <= y1 < H:
            return distort(x1, y1)
        return x1, y1

    # ---------------------------------
    # 格子線データ生成（可視化用）
    # ---------------------------------
    # ① 元格子
    lines_orig_h, lines_orig_v = generate_grid_lines(W, H, cells, N_points)

    # ③ 歪み後格子
    lines_dist_h, lines_dist_v = generate_grid_lines(W, H, cells, N_points, distort)

    # ⑤ 補正後格子
    lines_corr_h, lines_corr_v = generate_grid_lines(W, H, cells, N_points, correct)

    # ⑥ 補正→歪み（検算）
    lines_redist_h, lines_redist_v = generate_grid_lines(W, H, cells, N_points, correct_then_distort)

    # ---------------------------------
    # 描画
    # ---------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))

    def draw_lines(ax, lines_h, lines_v, color):
        for xs, ys in lines_h:
            ax.plot(xs, ys, color=color, linewidth=1)
        for xs, ys in lines_v:
            ax.plot(xs, ys, color=color, linewidth=1)

        # 画像座標っぽく上が0になるように
        ax.invert_yaxis()
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_aspect("equal")

    # ① 元画像（等間隔格子）
    draw_lines(axes[0, 0], lines_orig_h, lines_orig_v, "black")
    axes[0, 0].set_title("① 元画像（等間隔格子）")

    # ② 歪みベクトル場 (a→b) を矢印表示
    axes[0, 1].quiver(
        xx, yy,
        vx * scale_vec, vy * scale_vec,
        angles="xy", scale_units="xy", scale=1
    )
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_aspect("equal")
    axes[0, 1].set_xlim(0, W)
    axes[0, 1].set_ylim(H, 0)
    axes[0, 1].set_title("② 歪みベクトル場 (a→b)")

    # ③ 歪み画像（格子を歪ませる）
    draw_lines(axes[1, 0], lines_dist_h, lines_dist_v, "red")
    axes[1, 0].set_title("③ 歪み画像")

    # ④ 補正ベクトル場 (b→a) の点群（対応点での矢印）
    axes[1, 1].quiver(
        x_pos_corr, y_pos_corr,
        vx_corr_list * scale_vec, vy_corr_list * scale_vec,
        angles="xy", scale_units="xy", scale=1
    )
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_aspect("equal")
    axes[1, 1].set_xlim(0, W)
    axes[1, 1].set_ylim(H, 0)
    axes[1, 1].set_title("④ 歪み補正ベクトル場 (b→a)")

    # ⑤ 歪み補正画像（補正で元に戻るか）
    draw_lines(axes[2, 0], lines_corr_h, lines_corr_v, "green")
    axes[2, 0].set_title("⑤ 歪み補正画像")

    # ⑥ 補正後に歪みを再適用（合成が元に近いか）
    draw_lines(axes[2, 1], lines_redist_h, lines_redist_v, "magenta")
    axes[2, 1].set_title("⑥ 補正画像に歪みを再適用")

    plt.tight_layout()
    plt.show()