import os
from itertools import combinations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 15, 'axes.labelsize': 15, 'axes.titlesize': 15, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15})
from scipy.spatial.distance import cdist

def remove_outliers(F, z_thresh=2.5):
    center = np.median(F, axis=0)
    dist = np.linalg.norm(F - center, axis=1)
    z = (dist - dist.mean()) / dist.std()
    return np.abs(z) < z_thresh

def plot_pareto_2d(F, idx_selected, out_dir='pareto_out', prefix='pareto'):
    F = np.asarray(F, dtype=float)
    n_obj = F.shape[1]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen_F = F[idx_selected]
    cols_F = [f'J{i + 1}' for i in range(n_obj)]
    for i, j in combinations(range(n_obj), 2):
        plt.figure(figsize=(8, 6))
        plt.scatter(F[:, i], F[:, j], s=20, alpha=0.8)
        plt.scatter(chosen_F[i], chosen_F[j], s=160, marker='D', edgecolor='black', facecolor='none', linewidth=1.8, label='Selected solution')
        plt.xlabel(cols_F[i])
        plt.ylabel(cols_F[j])
        plt.grid(True, ls='--', alpha=0.4)
        plt.legend()
        plt.tight_layout()
        fname = f'{prefix}_{cols_F[i]}_vs_{cols_F[j]}_highlight.pdf'
        plt.savefig(out_dir / fname, dpi=220, bbox_inches='tight')
        plt.close()
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def plot_pareto_3d(F, idx_selected, out_dir='pareto_out', filename_base='pareto_3d', exclude_first=False, grid=True, surface='all', surface_alpha=0.1, elev=22, azim=40, unique_eps=1e-12, qhull_joggle=True, point_color='0.25', point_alpha=0.9, selected_size=80, selected_face='white', selected_edge='black', selected_lw=1.3, hull_color='0.75', hull_outline=True, hull_outline_color='0.35', hull_linewidth=0.9, figsize=(3.4, 3.2), dpi=320, legend=True, legend_loc='upper left', legend_fontsize=9):
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 or F.shape[1] != 3:
        print('[WARNING] plot_pareto_3d: F must have shape (n, 3).')
        return
    idx_selected = int(idx_selected)
    if not 0 <= idx_selected < len(F):
        print('[WARNING] plot_pareto_3d: idx_selected is out of range.')
        return
    try:
        from matplotlib.ticker import MaxNLocator
    except Exception as e:
        print('[WARNING] matplotlib ticker unavailable:', e)
        return
    p_star = np.asarray(F[idx_selected], float)
    mask = np.ones(len(F), dtype=bool)
    if exclude_first and len(F) > 1:
        mask[0] = False
    F_cloud = F[mask]
    if F_cloud.shape[0] == 0:
        print('[WARNING] Empty point cloud.')
        return
    if unique_eps and unique_eps > 0:
        key = np.round(F_cloud / unique_eps).astype(np.int64)
        _, keep = np.unique(key, axis=0, return_index=True)
        keep = np.sort(keep)
        F_geom = F_cloud[keep]
    else:
        F_geom = F_cloud

    def _pad(lim, frac=0.06):
        a, b = lim
        r = b - a if b > a else 1.0
        return (a - frac * r, b + frac * r)
    x, y, z = F_cloud.T
    xlim = _pad((x.min(), x.max()))
    ylim = _pad((y.min(), y.max()))
    zlim = _pad((z.min(), z.max()))
    modes = [None, 'hull', 'interp'] if surface == 'all' else [surface]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _planar_hull_patch(ax, P):
        try:
            from scipy.spatial import ConvexHull
        except Exception as e:
            print('[WARNING] scipy unavailable for planar hull:', e)
            return False
        if P.shape[0] < 3:
            return False
        if np.min(np.var(P, axis=0)) < 1e-12:
            return False
        C = P.mean(axis=0)
        A = P - C
        _, S, Vt = np.linalg.svd(A, full_matrices=False)
        e1, e2 = (Vt[0], Vt[1])
        uv = np.column_stack([A @ e1, A @ e2])
        try:
            hull2 = ConvexHull(uv)
        except Exception:
            return False
        verts_uv = uv[hull2.vertices]
        verts_3d = C + np.outer(verts_uv[:, 0], e1) + np.outer(verts_uv[:, 1], e2)
        centroid_3d = verts_3d.mean(axis=0)
        try:
            for i in range(len(verts_3d)):
                j = (i + 1) % len(verts_3d)
                tri = np.vstack([centroid_3d, verts_3d[i], verts_3d[j]])
                jitter = np.random.normal(0, 1e-10, tri.shape)
                tri_plot = tri + jitter
                ax.plot_trisurf(tri_plot[:, 0], tri_plot[:, 1], tri_plot[:, 2], color=hull_color, alpha=surface_alpha, linewidth=0.0, shade=False, zorder=1)
        except RuntimeError:
            print('[WARNING] plot_trisurf failed (singular data). Skipping surface.')
            return False
        if hull_outline:
            loop = np.vstack([verts_3d, verts_3d[0]])
            ax.plot(loop[:, 0], loop[:, 1], loop[:, 2], color=hull_outline_color, linewidth=hull_linewidth, zorder=2)
        return True
    for mode in modes:
        fig = plt.figure(figsize=figsize, constrained_layout=True)
        ax = fig.add_subplot(111, projection='3d')
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        if mode == 'hull':
            hull_done = False
            try:
                from scipy.spatial import ConvexHull
                if F_geom.shape[0] >= 4:
                    hull = ConvexHull(F_geom, qhull_options='QJ' if qhull_joggle else None)
                    for s in hull.simplices:
                        tri = F_geom[s]
                        ax.plot_trisurf(tri[:, 0], tri[:, 1], tri[:, 2], color=hull_color, alpha=surface_alpha, linewidth=0.0, shade=False, zorder=1)
                    hull_done = True
                else:
                    hull_done = False
            except Exception:
                hull_done = False
            if not hull_done:
                ok = _planar_hull_patch(ax, F_geom)
                if not ok:
                    pass
        elif mode == 'interp':
            try:
                from scipy.interpolate import griddata
                gx = np.linspace(*xlim, 60)
                gy = np.linspace(*ylim, 60)
                GX, GY = np.meshgrid(gx, gy)
                GZ = griddata(points=F_geom[:, :2], values=F_geom[:, 2], xi=(GX, GY), method='linear')
                if np.isfinite(GZ).any():
                    ax.plot_surface(GX, GY, GZ, color=hull_color, alpha=surface_alpha, linewidth=0.0, antialiased=True, shade=False, zorder=1)
            except Exception as e:
                print('[WARNING] interpolation failed:', e)
        ax.scatter(x, y, z, color=point_color, s=14, alpha=point_alpha, depthshade=False, linewidths=0, zorder=3)
        ax.scatter(p_star[0], p_star[1], p_star[2], s=selected_size, marker='D', facecolors=selected_face, edgecolors=selected_edge, linewidths=selected_lw, label=f'Selected solution', zorder=5)
        ax.set_xlabel('$J_1$', labelpad=4, fontsize=11)
        ax.set_ylabel('$J_2$', labelpad=4, fontsize=11)
        ax.set_zlabel('$J_3$', labelpad=10)
        ax.zaxis.label.set_rotation(90)
        ax.zaxis.label.set_verticalalignment('center')
        ax.zaxis.label.set_horizontalalignment('center')
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(labelsize=9, pad=1)
        if grid:
            ax.grid(True)
            for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                a._axinfo['grid']['linewidth'] = 0.4
                a._axinfo['grid']['linestyle'] = '-'
                a._axinfo['grid']['color'] = (0.85, 0.85, 0.85, 0.5)
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.set_edgecolor((0.88, 0.88, 0.88, 0.7))
            pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        ax.view_init(elev=elev, azim=azim)
        try:
            ax.set_box_aspect((1.0, 1.0, 0.75))
        except Exception:
            pass
        if legend:
            ax.legend(loc='upper left', frameon=False, fontsize=legend_fontsize, handlelength=1.2, handletextpad=0.4, borderpad=0.2, labelspacing=0.3)
        suffix = 'nosurface' if mode is None else str(mode)
        out_path = out_dir / f'{filename_base}_{suffix}.pdf'
        plt.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0.28)
        plt.close(fig)
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import MaxNLocator

def plot_pareto_3d_trisurf(F, idx_selected=None, out_dir='pareto_out', filename_base='pareto_3d_triangulated', exclude_first=False, cmap='viridis', surface_alpha=0.6, point_color='black', point_size=20, edge_color='none', elev=30, azim=45, figsize=(10, 8), dpi=300):
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 or F.shape[1] != 3:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = np.ones(len(F), dtype=bool)
    if exclude_first and len(F) > 1:
        mask[0] = False
    mask &= remove_outliers(F, z_thresh=2.5)
    F_plot = F[mask]
    if len(F_plot) < 3:
        print('[WARNING] Insufficient points for a surface (<3).')
        return
    x, y, z = F_plot.T
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    ax = fig.add_subplot(111, projection='3d')
    x_surf, y_surf = (x.copy(), y.copy())
    if np.var(x) < 1e-12 or np.var(y) < 1e-12:
        rng = np.random.default_rng(42)
        x_surf += rng.normal(0, 1e-10, size=x.shape)
        y_surf += rng.normal(0, 1e-10, size=y.shape)
    surf = None
    try:
        surf = ax.plot_trisurf(x_surf, y_surf, z, cmap=cmap, edgecolor=edge_color, alpha=surface_alpha, linewidth=0.1, antialiased=True, shade=True)
    except RuntimeError:
        print('[WARNING] QHull failed (data too collinear). Plotting scatter only.')
    ax.scatter(x, y, z, c=point_color, s=point_size, depthshade=False, zorder=10)
    if idx_selected is not None and 0 <= idx_selected < len(F):
        p_sel = F[idx_selected]
        ax.scatter(p_sel[0], p_sel[1], p_sel[2], s=point_size * 4, marker='D', color='white', edgecolors='black', linewidth=1.5, label='Selected solution', zorder=11)
    if surf is not None:
        cbar = fig.colorbar(surf, ax=ax, shrink=0.6, aspect=20, pad=0.05)
        cbar.set_label('$J_3$ Value', rotation=270, labelpad=15)
    ax.set_xlabel('$J_1$', labelpad=10)
    ax.set_ylabel('$J_2$', labelpad=10)
    ax.set_zlabel('$J_3$', labelpad=10)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.view_init(elev=elev, azim=azim)
    ax.legend(loc='upper left', frameon=False)
    out_path = out_dir / f'{filename_base}.pdf'
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight', pad_inches=0.28)
    plt.close(fig)
