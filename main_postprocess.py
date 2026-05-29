#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
import random

def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
plt.rcParams.update({'font.size': 20, 'axes.labelsize': 20, 'axes.titlesize': 20, 'xtick.labelsize': 20, 'ytick.labelsize': 20, 'legend.fontsize': 20})
from datetime import datetime
from config.config import load_config, Config
from core.params import SimpleParams, VAR_NAMES
from core.ode_model import solve_edo
from core.saturation import vec_func
from core.data_loader import load_experimental_dp, estimate_fmcap
from core.plotting import plot_pareto_2d, plot_pareto_3d, plot_pareto_3d_trisurf
from core.optimization import run_nsga2_core
from core.experiment_utils import compute_fw_schedule, detect_breakthrough_time, profile_plot_times
cfg = None

def has_experimental_data(cfg_like) -> bool:
    arq = getattr(cfg_like, 'ARQ_DP_EXP', None)
    return isinstance(arq, Path) and arq.exists()

def load_experimental_dp_for_cfg(cfg_like):
    return load_experimental_dp(getattr(cfg_like, 'ARQ_DP_EXP', None), cfg_like.tf, cfg_like.h_t, cfg_like.permeabilidade, cfg_like.vw, cfg_like.L, cfg_like.percentiles, cfg_like.core_name, window_size=getattr(cfg_like, 'dp_smoothing_window', 150), dp_processing=getattr(cfg_like, 'dp_processing', 'raw'), dp_preprocess_mode=getattr(cfg_like, 'dp_preprocess_mode', 'none'), dp_keep_prefix=getattr(cfg_like, 'dp_keep_prefix', None), dp_repeat_start=getattr(cfg_like, 'dp_repeat_start', None), dp_repeat_end=getattr(cfg_like, 'dp_repeat_end', None), dp_repeat_count=getattr(cfg_like, 'dp_repeat_count', None), dp_keep_suffix_from=getattr(cfg_like, 'dp_keep_suffix_from', None))

def load_experimental_curve_for_plot(cfg_like):
    if not has_experimental_data(cfg_like):
        return (None, None)
    t_exp, dp_exp_si, _, _ = load_experimental_dp_for_cfg(cfg_like)
    return (np.asarray(t_exp, dtype=float), np.asarray(dp_exp_si, dtype=float) / 1000000.0)

def normalize_objectives(F: np.ndarray):
    F = np.asarray(F, float)
    mins = F.min(axis=0)
    maxs = F.max(axis=0)
    rng = np.where(maxs - mins == 0.0, 1.0, maxs - mins)
    Fn = (F - mins) / rng
    return (Fn, mins, maxs)

def pick_by_weights(F: np.ndarray, weights=(0.8, 0.1, 0.1), method='sum'):
    F = np.asarray(F, float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    Fn, *_ = normalize_objectives(F)
    if method == 'sum':
        scores = (Fn * w).sum(axis=1)
    elif method == 'tcheby':
        scores = np.max(Fn * w, axis=1)
    else:
        raise ValueError("method deve ser 'sum' ou 'tcheby'.")
    idx = int(np.argmin(scores))
    return (idx, scores)

def knee_by_tcheby(F: np.ndarray):
    return pick_by_weights(F, (1.0, 1.0, 1.0), method='tcheby')[0]

def knee_by_perp_distance(F: np.ndarray):
    F = np.asarray(F, float)
    Fn, *_ = normalize_objectives(F)
    A = np.zeros(Fn.shape[1])
    B = np.ones(Fn.shape[1])
    AB = B - A
    AB2 = np.dot(AB, AB)
    if AB2 == 0:
        return int(np.argmin(np.linalg.norm(Fn, axis=1)))
    PA = Fn - A
    t = PA @ AB / AB2
    foot = A + np.outer(t, AB)
    dist = np.linalg.norm(Fn - foot, axis=1)
    return int(np.argmax(dist))

def build_piecewise_piston_volume(t, percentiles, fg_labels, q_in, V0, porc=0.01, epsilon=0.0001):
    t = np.asarray(t, dtype=float)
    V = np.zeros_like(t, dtype=float)
    p = [float(x) for x in percentiles]
    fg_vals = [float(x) for x in fg_labels]
    if len(p) != len(fg_vals) + 1:
        raise ValueError('Expected len(percentiles) = len(fg_labels) + 1.')
    V_stage0 = float(V0)
    V0_global = float(V0)
    for k, fg in enumerate(fg_vals):
        t0 = p[k]
        t1 = p[k + 1]
        q_fg = float(q_in) * float(fg)
        if q_fg <= 0.0:
            q_fg = 1e-12
        tau_end = max(0.0, t1 - t0)
        if k == 0:
            mask = t <= t1
        else:
            mask = (t > t0) & (t <= t1)
        idx_mask = np.where(mask)[0]
        tau = np.maximum(t[idx_mask] - t0, 0.0)
        T_first = (1.0 - float(porc)) * V_stage0 / q_fg + float(epsilon)
        first_cycle = tau <= T_first
        if np.any(first_cycle):
            V_local = V_stage0 - q_fg * np.mod(tau[first_cycle], T_first)
            V[idx_mask[first_cycle]] = V_local
        if np.any(~first_cycle):
            tau_after = tau[~first_cycle] - T_first
            T_global = (1.0 - float(porc)) * V0_global / q_fg + float(epsilon)
            V_local = V0_global - q_fg * np.mod(tau_after, T_global)
            V[idx_mask[~first_cycle]] = V_local
        if tau_end <= T_first:
            V_stage0 = V_stage0 - q_fg * np.mod(tau_end, T_first)
        else:
            tau_after_end = tau_end - T_first
            T_global = (1.0 - float(porc)) * V0_global / q_fg + float(epsilon)
            V_stage0 = V0_global - q_fg * np.mod(tau_after_end, T_global)
    mask_after = t > p[-1]
    if np.any(mask_after):
        V[mask_after] = V_stage0
    return V

def load_pareto_front(npz_path=None):
    global cfg
    if cfg is None:
        raise RuntimeError('cfg ainda não foi carregado. Chame load_config no main().')
    if npz_path is None:
        npz_path = Path(cfg.NPZ_PARETO)
    else:
        npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f'{npz_path} not found. Run the fit first (or use --run-fit).')
    data = np.load(npz_path, allow_pickle=True)
    if 'F' not in data.files or 'X' not in data.files:
        raise ValueError(f'{npz_path} não contém F e X. Arquivo inválido de Pareto.')
    F = np.atleast_2d(data['F']).astype(float)
    X = np.atleast_2d(data['X']).astype(float)
    if 'var_names' in data.files:
        var_names = [str(v) for v in data['var_names']]
    else:
        from core.params import VAR_NAMES
        var_names = list(VAR_NAMES)
        print(f"[WARNING] '{npz_path.name}' does not contain 'var_names'. Using the default VAR_NAMES from the code.")
    return (F, X, var_names)

def analysis_only(F: np.ndarray, out_dir: Path):
    global cfg
    out_dir.mkdir(parents=True, exist_ok=True)
    core_name = getattr(cfg, 'core_name', 'core')
    idx_highlight = knee_by_tcheby(F)
    plot_pareto_2d(F, idx_selected=idx_highlight, out_dir=out_dir, prefix=f'pareto_{core_name}')
    if F.shape[1] == 3:
        plot_pareto_3d(F, idx_selected=idx_highlight, out_dir=out_dir)
        plot_pareto_3d_trisurf(F, idx_selected=idx_highlight, out_dir=out_dir, filename_base='pareto_3d_triangulated')

def plot_solution_by_id(idx, F, X, var_names, t, dp_exp, fmcap, steps, out_dir):
    global cfg
    param_dict = {k: float(v) for k, v in zip(var_names, X[idx])}
    param_dict.update(dict(A_w=cfg.A_core, porc=0.01, V0=0.00048079, beta_g=1.0, epcap=0.0))
    params_i = SimpleParams()
    for k, v in param_dict.items():
        params_i[k] = v
    dp_i, _, _, Pg_i, Sw_i, _, *_ = solve_edo(params_i, cfg.Pg_teste, cfg.Swc, cfg.Sgr, cfg.vw, cfg.phi, cfg.mi_w, cfg.mi_g, cfg.permeabilidade, cfg.h_t, t, steps, cfg.rhog_0, cfg.rhow, cfg.g, cfg.L, cfg.d, cfg.NVOL, cfg.modelo_compressibilidade, cfg.q_in, cfg.P_entry, cfg.n_pc, fmcap, cfg.sigma_wg, core_name=cfg.core_name, percentiles=cfg.percentiles, fg_labels=cfg.fg_labels)
    dp_i_MPa = np.maximum(np.asarray(dp_i, float), 0.0) / 1000000.0
    plt.figure(figsize=(10, 6))
    if dp_exp is not None:
        plt.plot(t, dp_exp / 1000000.0, color='black', linewidth=2.0, label='Experimental', zorder=10)
    plt.plot(t, dp_i_MPa, color='red', linewidth=1.4, linestyle='--', label=f'Solution idx={idx}', zorder=8)
    plt.xlabel('Time [s]')
    plt.ylabel('Pressure Drop [MPa]')
    plt.grid(True, linestyle=':')
    plt.legend()
    core_name = getattr(cfg, 'core_name', 'core')
    out = out_dir / f'dp_solution_idx_{idx}.png'
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()

def run_best_and_plots(F: np.ndarray, X: np.ndarray, var_names, weights=(0.8, 0.1, 0.1), method='sum', out_dir=None):
    global cfg
    core_name = getattr(cfg, 'core_name', 'core')
    if out_dir is None:
        npz_path = Path(cfg.NPZ_PARETO)
        out_dir = npz_path.parent if npz_path.suffix else npz_path
    out_dir.mkdir(parents=True, exist_ok=True)
    i_star, scores = pick_by_weights(F, weights=weights, method=method)
    chosen_F = F[i_star]
    x_best = X[i_star]
    best_params = {k: float(v) for k, v in zip(var_names, x_best)}
    best_params.update(dict(A_w=cfg.A_core, porc=0.01, V0=0.00048079, beta_g=1.0, epcap=0.0))
    params_csv_path = out_dir / f'melhor_params_{core_name}.csv'
    pd.DataFrame([{'param': k, 'value': v} for k, v in best_params.items()]).to_csv(params_csv_path, index=False)
    print(f'[INFO] Fit result: idx={i_star}, J1={chosen_F[0]:.3e}, J2={chosen_F[1]:.3e}, J3={chosen_F[2]:.3e}')
    print(f'[INFO] Parameters saved to: {params_csv_path}')
    for name in var_names:
        print(f'[INFO] {name} = {best_params[name]:.6g}')
    with open(out_dir / f'melhor_por_pesos_{core_name}.json', 'w') as f:
        json.dump({'idx': int(i_star), 'weights': [float(w) for w in weights], 'method': method, 'objectives': {'J1': float(chosen_F[0]), 'J2': float(chosen_F[1]), 'J3': float(chosen_F[2])}, 'params': {k: float(v) for k, v in zip(var_names, x_best)}, 'fixos': {'A_w': float(cfg.A_core), 'porc': 0.01, 'V0': 0.00048079, 'beta_g': 1.0, 'epcap': 0.0}}, f, indent=2)
    cols_F = [f'J{i + 1}' for i in range(F.shape[1])]
    front_df = pd.DataFrame(np.hstack([F, X]), columns=cols_F + list(var_names))
    front_df['idx'] = np.arange(len(F))
    front_df['selected'] = (front_df['idx'] == i_star).astype(int)
    pareto_csv_path = out_dir / f'pareto_solutions_with_choice_{core_name}.csv'
    front_df.to_csv(pareto_csv_path, index=False)
    print(f'[INFO] Pareto front saved to: {pareto_csv_path}')
    plot_pareto_2d(F, idx_selected=i_star, out_dir=out_dir, prefix=f'pareto_{core_name}')
    print(f'[OK] Pareto 2D figures generated in: {out_dir}')
    if F.shape[1] == 3:
        plot_pareto_3d(F, idx_selected=i_star, out_dir=out_dir)
        print(f'[OK] Pareto 3D figures generated in: {out_dir}')
        plot_pareto_3d_trisurf(F, idx_selected=i_star, out_dir=out_dir, filename_base='pareto_3d_triangulated')
        print(f"[OK] Figure generated: {out_dir / 'pareto_3d_triangulated.pdf'}")
    exp_available = has_experimental_data(cfg)
    if exp_available:
        t, dp_exp, dP_media_estacionario, mu_app_estacionario = load_experimental_dp_for_cfg(cfg)
    else:
        print(f'[WARNING] ARQ_DP_EXP {getattr(cfg, "ARQ_DP_EXP", None)} not found; continuing without experimental data.')
        t = np.arange(0.0, float(cfg.tf) + 1e-12, float(cfg.h_t))
        dp_exp = None
        dP_media_estacionario = None
        mu_app_estacionario = None
    fmcap = estimate_fmcap(dp_exp, cfg.permeabilidade, cfg.vw, cfg.sigma_wg)
    steps = len(t)
    n_solutions = X.shape[0]
    cmap = plt.get_cmap('tab20', max(n_solutions, 1))
    plt.figure(figsize=(10, 4))
    if dp_exp is not None:
        dp_exp_MPa = dp_exp / 1000000.0
        plt.plot(t, dp_exp_MPa, color='black', linewidth=2.2, label='Experimental', zorder=10)
    params_like = SimpleParams()
    for k, v in best_params.items():
        params_like[k] = v
    dp, prod_agua_acum, prod_gas_acum, Pg_sim, Sw_sim, prod_total_acum, qw_out, qg_out, q_total_out = solve_edo(params_like, cfg.Pg_teste, cfg.Swc, cfg.Sgr, cfg.vw, cfg.phi, cfg.mi_w, cfg.mi_g, cfg.permeabilidade, cfg.h_t, t, steps, cfg.rhog_0, cfg.rhow, cfg.g, cfg.L, cfg.d, cfg.NVOL, cfg.modelo_compressibilidade, cfg.q_in, cfg.P_entry, cfg.n_pc, fmcap, cfg.sigma_wg, core_name=cfg.core_name, percentiles=cfg.percentiles, fg_labels=cfg.fg_labels)
    Sw_sim_avg_time = Sw_sim[:, -1]
    sw_medias_estacionarias = []
    for i in range(len(cfg.percentiles) - 1):
        t_start = cfg.percentiles[i]
        t_end = cfg.percentiles[i + 1]
        duration = t_end - t_start
        t_corte = t_end - 0.1 * duration
        mask_10_percent = (t >= t_corte) & (t <= t_end)
        if np.any(mask_10_percent):
            sw_medio_estagio = np.mean(Sw_sim_avg_time[mask_10_percent])
        else:
            idx_end = np.abs(t - t_end).argmin()
            sw_medio_estagio = Sw_sim_avg_time[idx_end]
        sw_medias_estacionarias.append(sw_medio_estagio)
    Sw_model_curve = np.array(sw_medias_estacionarias)
    plt.rcParams.update({'figure.dpi': 120, 'font.size': 20})
    dp_sim_MPa = np.maximum(np.asarray(dp, float), 0.0) / 1000000.0
    pd.DataFrame({'t': t, 'dp_MPa': dp_sim_MPa}).to_csv(out_dir / f'dp_sim_{core_name}.csv', index=False)
    plt.figure(figsize=(10, 6))
    plt.plot(t, dp_sim_MPa, color='b')
    plt.ylabel('Pressure Drop [MPa]')
    plt.xlabel('Time [s]')
    plt.grid(True, linestyle=':')
    plt.tight_layout()
    plt.savefig(out_dir / 'dp_EDO.pdf', format='pdf', dpi=300)
    plt.close()
    print(f"[OK] Figure generated: {out_dir / 'dp_EDO.pdf'}")
    fw = compute_fw_schedule(t, cfg.percentiles, cfg.fg_labels)
    fg_t = 1.0 - fw
    q_out = best_params['alpha'] * np.maximum(Pg_sim[:, 0] - Pg_sim[:, 1], 0.0) / Pg_sim[:, 0]
    t_bt = np.asarray(t, float)
    Qg_out = np.asarray(qg_out * cfg.A_core, float)
    bt_sim = detect_breakthrough_time(t_bt, Qg_out, threshold=getattr(cfg, 'breakthrough_eps', 1e-12), min_consecutive=getattr(cfg, 'breakthrough_min_points', 5))
    q_w_in = cfg.vw * cfg.A_core * fw
    q_total = q_out + q_w_in
    q_total_real = q_w_in + q_out
    fw_real = np.divide(q_w_in, q_total_real, out=np.zeros_like(q_w_in), where=q_total_real > 1e-12)
    for name, arr, yl in [('q_total.pdf', q_total, 'q_total [m/s]'), ('q_water.pdf', q_w_in, 'q_w [m/s]'), ('q_int.pdf', q_out, 'q_int [m/s]'), ('qg_out.pdf', qg_out * cfg.A_core, 'qg_out [m^3/s]')]:
        plt.figure(figsize=(10, 6))
        plt.plot(t, arr)
        plt.xlabel('Time [s]')
        plt.ylabel(yl)
        plt.grid(True, linestyle=':')
        plt.tight_layout()
        plt.savefig(out_dir / name, format='pdf', dpi=300)
        plt.close()
        print(f'[OK] Figure generated: {out_dir / name}')
    V = build_piecewise_piston_volume(t=t, percentiles=cfg.percentiles, fg_labels=cfg.fg_labels, q_in=cfg.q_in, V0=getattr(cfg, 'V0', 0.00048079), porc=0.01, epsilon=0.0001)
    plt.figure(figsize=(10, 6))
    plt.plot(t, V)
    plt.xlabel('Time [s]')
    plt.ylabel('V [m³]')
    plt.grid(True, linestyle=':')
    plt.tight_layout()
    plt.savefig(out_dir / 'vol.pdf', format='pdf', dpi=300)
    plt.close()
    print(f"[OK] Figure generated: {out_dir / 'vol.pdf'}")
    tempos_desejados = profile_plot_times(cfg.tf, t_max=getattr(cfg, 'profile_plot_t_max', None), dt=getattr(cfg, 'profile_plot_dt', None))
    tempos_indices = [int(np.abs(t - tempo).argmin()) for tempo in tempos_desejados]
    tempos_rotulos = [f'{t[i]:.0f} s' for i in tempos_indices]
    espaco = np.linspace(0, cfg.L, cfg.NVOL)
    plt.figure(figsize=(10, 6))
    for idx, label in zip(tempos_indices, tempos_rotulos):
        plt.plot(espaco, Pg_sim[idx, :] / 1000000.0, label=f't = {label}')
    plt.xlabel('x [m]')
    plt.ylabel('Pressure [MPa]')
    plt.grid(True, linestyle=':')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / 'pressure_profiles.pdf', format='pdf', dpi=300)
    plt.close()
    print(f"[OK] Figure generated: {out_dir / 'pressure_profiles.pdf'}")
    plt.figure(figsize=(10, 6))
    for idx, label in zip(tempos_indices, tempos_rotulos):
        plt.plot(espaco[1:-1], Sw_sim[idx, 1:-1], label=f't = {label}')
    plt.xlabel('x [m]')
    plt.ylabel('$S_w$ [-]')
    plt.grid(True, linestyle=':')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / 'saturation_profiles.pdf', format='pdf', dpi=300)
    plt.close()
    print(f"[OK] Figure generated: {out_dir / 'saturation_profiles.pdf'}")
    fg_pts = np.array(cfg.fg_labels, dtype=float)

    def fw_corey_foam(Sw, Swc, Sgr, krw0, krg0, nw, ng, mu_w, mu_g, fmmob, SF, sfbet):
        Sw_min = Swc + 1e-08
        Sw_max = 1.0 - Sgr - 1e-08
        Sw = np.clip(Sw, Sw_min, Sw_max)
        denom = 1.0 - Swc - Sgr
        Sw_star = (Sw - Swc) / denom
        krw = krw0 * np.maximum(Sw_star, 0.0) ** nw
        krg = krg0 * np.maximum(1.0 - Sw_star, 0.0) ** ng
        lamb_w = krw / mu_w
        lamb_g = krg / mu_g
        Fdry = 0.5 + 1.0 / np.pi * np.arctan(sfbet * (Sw - SF))
        mrf = 1.0 + fmmob * Fdry
        lamb_t = lamb_w + lamb_g / mrf
        return lamb_w / lamb_t

    def solve_Sw_bissection_foam(fg, vt, Swc, Sgr, krw0, krg0, nw, ng, mu_w, mu_g, fmmob, SF, sfbet, tol=1e-08, max_iter=100):
        target = 1.0 - fg
        Sw_min = Swc + 1e-06
        Sw_max = 1.0 - Sgr - 1e-06

        def F(Sw_val):
            return fw_corey_foam(Sw_val, Swc, Sgr, krw0, krg0, nw, ng, mu_w, mu_g, fmmob, SF, sfbet) - target
        Fa = F(Sw_min)
        Fb = F(Sw_max)
        if Fa * Fb > 0.0:
            if abs(Fa) < abs(Fb):
                return (Sw_min, False)
            else:
                return (Sw_max, False)
        a, b = (Sw_min, Sw_max)
        for _ in range(max_iter):
            m = 0.5 * (a + b)
            Fm = F(m)
            if abs(Fm) < tol or (b - a) * 0.5 < tol:
                return (m, True)
            if Fa * Fm < 0.0:
                b = m
                Fb = Fm
            else:
                a = m
                Fa = Fm
        m = 0.5 * (a + b)
        return (m, False)

    def water_saturation_foam_from_fg(fg_array, Swc, Sgr, krw0, nw, krg0, ng, fmmob, SF, sfbet, mu_w, mu_g, vt):
        fg_array = np.asarray(fg_array, dtype=float)
        Sw_est = np.zeros_like(fg_array, dtype=float)
        for i, fg in enumerate(fg_array):
            Sw_i, ok = solve_Sw_bissection_foam(fg, vt, Swc, Sgr, krw0, krg0, nw, ng, mu_w, mu_g, fmmob, SF, sfbet)
            if not ok:
                print(f'[WARNING] Foam bisection used the boundary for fg={fg:.3f}. Sw_i={Sw_i:.4f}')
            Sw_est[i] = Sw_i
        return Sw_est
    Sw_est = water_saturation_foam_from_fg(cfg.fg_labels, cfg.Swc, cfg.Sgr, best_params['krw0'], best_params['nw'], best_params['krg0'], best_params['ng'], best_params['fmmob'], best_params['SF'], best_params['sfbet'], cfg.mi_w, cfg.mi_g, vt=cfg.vw)
    _, muapp_model, dp_grad_model = vec_func(Sw_est, cfg.Swc, cfg.Sgr, best_params['krw0'], best_params['nw'], best_params['krg0'], best_params['ng'], cfg.mi_w, cfg.mi_g, best_params['fmmob'], best_params['SF'], best_params['sfbet'], cfg.vw, cfg.permeabilidade)
    dP_model_curve = dp_grad_model * cfg.L
    if dp_exp is not None:
        dp_aux = np.asarray(dp_exp, dtype=float) / 1000000.0
        int_idx_aux = [int(np.abs(t - p).argmin()) for p in cfg.percentiles]
        cores = plt.cm.tab10.colors
        plt.figure(figsize=(10, 6))
        for i in range(len(int_idx_aux) - 1):
            i0, i1 = (int_idx_aux[i], int_idx_aux[i + 1])
            if i1 > i0:
                plt.plot(t[i0:i1], dp_aux[i0:i1], color=cores[i], label=f'{cfg.fg_labels[i]:.2f}')
        plt.plot(t, dp_sim_MPa, color='black', linewidth=1.8, label='Model')
        times_fg = np.array(cfg.percentiles[1:], float)
        idx_fg = np.array([int(np.abs(t - tau).argmin()) for tau in times_fg], int)
        medias_estacionarias = []
        for i in range(len(cfg.percentiles) - 1):
            t_start = cfg.percentiles[i]
            t_end = cfg.percentiles[i + 1]
            duration = t_end - t_start
            t_corte = t_end - 0.1 * duration
            mask_10_percent = (t >= t_corte) & (t <= t_end)
            if np.any(mask_10_percent):
                dp_medio = np.mean(dp_sim_MPa[mask_10_percent])
            else:
                idx_end = np.abs(t - t_end).argmin()
                dp_medio = dp_sim_MPa[idx_end]
            medias_estacionarias.append(dp_medio)
        dP_model_curve = np.array(medias_estacionarias) * 1000000.0
        xlim = plt.xlim()
        dx = 0.01 * (xlim[1] - xlim[0])
        y_top = plt.ylim()[1] * 0.95
        plt.axvline(x=bt_sim, color='blue', linestyle='--', linewidth=1.5)
        plt.text(bt_sim + 3 * dx, y_top, 'Simulated BT', rotation=90, va='top', ha='right', color='blue', fontsize=15)
        bt_exp = float(getattr(cfg, 'bt_exp', 0.0))
        if bt_exp > 0.0:
            plt.axvline(x=bt_exp, color='black', linestyle=':', linewidth=1.8)
            plt.text(bt_exp + dx, y_top, 'Experimental BT', rotation=90, va='top', ha='left', color='black', fontsize=15)
        plt.ylabel('Pressure Drop [MPa]')
        plt.xlabel('Time [s]')
        plt.legend(title='$f_{g}$')
        plt.grid(True, linestyle=':')
        plt.tight_layout()
        plt.savefig(out_dir / 'pressure_drop_intervals_vs_model_estacionario.pdf', dpi=300)
        plt.close()
        print(f"[OK] Figure generated: {out_dir / 'pressure_drop_intervals_vs_model_estacionario.pdf'}")
    else:
        print('[WARNING] Skipping pressure_drop_intervals_vs_model_estacionario.pdf because experimental pressure data is unavailable.')
    idx_knee_tch = knee_by_tcheby(F)
    idx_knee_perp = knee_by_perp_distance(F)
    with open(out_dir / 'knee_suggestions.json', 'w') as f:
        json.dump({'knee_tcheby_idx': int(idx_knee_tch), 'J_knee_tcheby': F[idx_knee_tch].tolist(), 'knee_perp_idx': int(idx_knee_perp), 'J_knee_perp': F[idx_knee_perp].tolist()}, f, indent=2)
    color_in = '#1f77b4'
    color_out = '#ff7f0e'
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax = axes[0]
    ax.plot(t, q_w_in / cfg.A_core, label='Water Inflow', color=color_in, linewidth=4)
    ax.plot(t[:], qw_out[:], label='Water Outflow', color=color_out, linewidth=4, linestyle='--')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Water Superficial Velocity [m/s]')
    ax.grid(True, linestyle=':')
    ax.legend()
    ax.text(0.5, -0.18, '(a) Aqueous phase.', transform=ax.transAxes, ha='center', va='top', fontsize=18, fontweight='normal')
    ax = axes[1]
    ax.plot(t, q_out / cfg.A_core, label='Gas Inflow', color=color_in, linewidth=4)
    ax.plot(t[:], qg_out[:], label='Gas Outflow', color=color_out, linewidth=4, linestyle='--')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Gas Superficial Velocity [m/s]')
    ax.grid(True, linestyle=':')
    ax.legend()
    ax.text(0.5, -0.18, '(b) Gaseous phase.', transform=ax.transAxes, ha='center', va='top', fontsize=18, fontweight='normal')
    plt.subplots_adjust(bottom=0.18, wspace=0.2, left=0.06, right=0.96)
    plt.savefig(out_dir / 'production_water_gas.pdf', format='pdf', dpi=300)
    plt.close()
    print(f"[OK] Figure generated: {out_dir / 'production_water_gas.pdf'}")

    def fg_time_series(t, t_breaks, fg_vals):
        fg = np.zeros_like(t, dtype=float)
        for i in range(len(fg_vals)):
            mask = (t >= t_breaks[i]) & (t < t_breaks[i + 1])
            fg[mask] = fg_vals[i]
        fg[t >= t_breaks[-1]] = fg_vals[-1]
        return fg
    fg_t = fg_time_series(t[:-1], cfg.percentiles, cfg.fg_labels)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t[:-1], q_out[:-1] / cfg.A_core, color='black', label='Model-predicted $v_g$')
    ax.plot(t[:-1], cfg.vw * fg_t, '--', color='orange', label='Prescribed $v_g = v_t f_g$')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Gas Superficial Velocity [m/s]')
    ax.grid(True, linestyle=':')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'comp_vg_saidapistao.pdf', format='pdf', dpi=300)
    plt.close(fig)
    print(f"[OK] Figure generated: {out_dir / 'comp_vg_saidapistao.pdf'}")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(t[:-1], q_out[:-1] / cfg.A_core * (Pg_sim[:-1, 0] / Pg_sim[:-1, 1]), label='Simulated vg')
    ax.plot(t[:-1], cfg.vw * fg_t, '--', label='Injected vg = vt · fg(t)')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Gas Superficial Velocity [m/s]')
    ax.grid(True, linestyle=':')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'comp_vg_entradacore.pdf', format='pdf', dpi=300)
    plt.close(fig)
    print(f"[OK] Figure generated: {out_dir / 'comp_vg_entradacore.pdf'}")
    fg_pistao = q_out[:-1] / cfg.A_core / cfg.vw
    fg_core = q_out[:-1] / cfg.A_core * (Pg_sim[:-1, 0] / Pg_sim[:-1, 1]) / (cfg.vw * (1 - fg_t) + q_out[:-1] / cfg.A_core * (Pg_sim[:-1, 0] / Pg_sim[:-1, 1]))
    diferenca = fg_core - fg_pistao
    times_fg = np.array(cfg.percentiles[1:], float)
    idx_fg = np.array([int(np.abs(t[:-1] - tau).argmin()) for tau in times_fg], int)
    medias_estacionarias = []
    for i in range(len(cfg.percentiles) - 1):
        t_start = cfg.percentiles[i]
        t_end = cfg.percentiles[i + 1]
        duration = t_end - t_start
        t_corte = t_end - 0.01 * duration
        mask_10_percent = (t[:-1] >= t_corte) & (t[:-1] <= t_end)
        if np.any(mask_10_percent):
            fg_medio = np.mean(fg_core[mask_10_percent])
        else:
            idx_end = np.abs(t[:-1] - t_end).argmin()
            fg_medio = fg_core[idx_end]
        medias_estacionarias.append(fg_medio)
    fg_certo = np.array(medias_estacionarias)

def load_best_params_for_cfg(cfg_local, npz_path=None, weights=(0.5, 0.2, 0.3), method='sum', solution_id=None):
    if npz_path is None:
        npz_path = Path(cfg.NPZ_PARETO)
    else:
        npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    F = np.atleast_2d(data['F']).astype(float)
    X = np.atleast_2d(data['X']).astype(float)
    var_names = [str(v) for v in data['var_names']] if 'var_names' in data.files else list(VAR_NAMES)
    if solution_id is None:
        i_star, _ = pick_by_weights(F, weights=weights, method=method)
    else:
        i_star = int(solution_id)
        if not 0 <= i_star < len(X):
            raise IndexError(f'solution_id out of range: {i_star}')
    x_best = X[i_star]
    best_params = {k: float(v) for k, v in zip(var_names, x_best)}
    best_params.update(dict(A_w=cfg_local.A_core, porc=0.01, V0=0.00048079, beta_g=1.0, epcap=0.0))
    params_like = SimpleParams()
    for k, v in best_params.items():
        params_like[k] = v
    return params_like

def run_one_cfg_and_get_dp(cfg_path, npz_path=None, weights=(0.5, 0.2, 0.3), method='sum', params_like=None, fmcap_override=None):
    cfg_local = load_config(cfg_path)
    if params_like is None:
        params_like = load_best_params_for_cfg(cfg_local, npz_path=npz_path, weights=weights, method=method)
    if has_experimental_data(cfg_local):
        t, dp_exp, dP_media_estacionario, mu_app_estacionario = load_experimental_dp_for_cfg(cfg_local)
        df_raw = pd.read_csv(cfg_local.ARQ_DP_EXP, sep='\t')
        t_exp_raw = df_raw['Tempo (s)'].to_numpy()
        dp_exp_raw = df_raw['Pressão (MPa)'].to_numpy()
        mask = t_exp_raw <= cfg_local.tf
        t_exp_raw = t_exp_raw[mask]
        dp_exp_raw = dp_exp_raw[mask]
    else:
        t = np.arange(0.0, float(cfg_local.tf) + 1e-12, float(cfg_local.h_t))
        dp_exp = None
        dP_media_estacionario = None
        mu_app_estacionario = None
        t_exp_raw = np.array([], dtype=float)
        dp_exp_raw = np.array([], dtype=float)
    if fmcap_override is None:
        fmcap = estimate_fmcap(dp_exp, cfg_local.permeabilidade, cfg_local.vw, cfg_local.sigma_wg)
    else:
        fmcap = fmcap_override
    steps = len(t)
    dp, *_ = solve_edo(params_like, cfg_local.Pg_teste, cfg_local.Swc, cfg_local.Sgr, cfg_local.vw, cfg_local.phi, cfg_local.mi_w, cfg_local.mi_g, cfg_local.permeabilidade, cfg_local.h_t, t, steps, cfg_local.rhog_0, cfg_local.rhow, cfg_local.g, cfg_local.L, cfg_local.d, cfg_local.NVOL, cfg_local.modelo_compressibilidade, cfg_local.q_in, cfg_local.P_entry, cfg_local.n_pc, fmcap, cfg_local.sigma_wg, core_name=cfg_local.core_name, percentiles=cfg_local.percentiles, fg_labels=cfg_local.fg_labels)
    dp_sim_MPa = np.maximum(np.asarray(dp, float), 0.0) / 1000000.0
    return (cfg_local, t, (t_exp_raw, dp_exp_raw), dp_sim_MPa)

def compare_capillary_pressure(cfg_local, out_dir: Path, npz_path=None, weights=(0.5, 0.2, 0.3), method='sum', solution_id=None):
    params_like = load_best_params_for_cfg(cfg_local, npz_path=npz_path, weights=weights, method=method, solution_id=solution_id)
    if has_experimental_data(cfg_local):
        t, dp_exp_si, _, _ = load_experimental_dp_for_cfg(cfg_local)
        t_exp_plot = np.asarray(t, dtype=float)
        dp_exp_plot_mpa = np.asarray(dp_exp_si, dtype=float) / 1000000.0
    else:
        t = np.arange(0.0, float(cfg_local.tf) + 1e-12, float(cfg_local.h_t))
        dp_exp_si = None
        t_exp_plot, dp_exp_plot_mpa = (None, None)
    fmcap = estimate_fmcap(dp_exp_si, cfg_local.permeabilidade, cfg_local.vw, cfg_local.sigma_wg)
    common_args = (params_like, cfg_local.Pg_teste, cfg_local.Swc, cfg_local.Sgr, cfg_local.vw, cfg_local.phi, cfg_local.mi_w, cfg_local.mi_g, cfg_local.permeabilidade, cfg_local.h_t, t, len(t), cfg_local.rhog_0, cfg_local.rhow, cfg_local.g, cfg_local.L, cfg_local.d, cfg_local.NVOL, cfg_local.modelo_compressibilidade, cfg_local.q_in, fmcap, cfg_local.sigma_wg)
    dp_no_pc, *_ = solve_edo(*common_args[:20], 0.0, 1.0, *common_args[20:], core_name=cfg_local.core_name, percentiles=cfg_local.percentiles, fg_labels=cfg_local.fg_labels)
    dp_pc, *_ = solve_edo_capillary(*common_args[:20], cfg_local.P_entry, cfg_local.n_pc, *common_args[20:], core_name=cfg_local.core_name, percentiles=cfg_local.percentiles, fg_labels=cfg_local.fg_labels)
    dp_no_pc_mpa = np.maximum(np.asarray(dp_no_pc, dtype=float) / 1000000.0, 0.0)
    dp_pc_mpa = np.maximum(np.asarray(dp_pc, dtype=float) / 1000000.0, 0.0)
    plt.figure(figsize=(10, 6))
    if t_exp_plot is not None and dp_exp_plot_mpa is not None:
        plt.plot(t_exp_plot, dp_exp_plot_mpa, color='black', linewidth=2.2, label='Experimental pressure')
    plt.plot(t, dp_no_pc_mpa, color='#1f77b4', linewidth=2.0, label='Without capillary pressure')
    plt.plot(t, dp_pc_mpa, color='#d62728', linewidth=2.0, linestyle='--', label='With capillary pressure')
    plt.xlabel('Time [s]')
    plt.ylabel('Pressure Drop [MPa]')
    plt.grid(True, linestyle=':')
    plt.legend()
    plt.tight_layout()
    out_path = out_dir / f'pressure_drop_capillary_compare_{cfg_local.core_name}.pdf'
    plt.savefig(out_path, format='pdf', dpi=300)
    plt.close()

def parse_args():
    p = argparse.ArgumentParser(description='Optimization post-processing (foam core)')
    p.add_argument('--run-fit', action='store_true', help='Run the optimization (NSGA2) before post-processing.')
    p.add_argument('--analysis-only', action='store_true', help='Analyze the Pareto front only (without ODE or fitting).')
    p.add_argument('--weights', nargs=3, type=float, metavar=('W1', 'W2', 'W3'), help='Weights for selecting a solution from (J1, J2, J3).')
    p.add_argument('--method', choices=['sum', 'tcheby'], default='sum', help='Objective aggregation method (sum or tcheby).')
    p.add_argument('--config', type=str, default='input/input_experiment1.dat', help='Configuration .dat file (for example: input/input_experiment1.dat).')
    p.add_argument('--npz-path', type=str, help='Path to an existing .npz file containing the Pareto front. Useful for post-processing without running the optimization again.')
    p.add_argument('--compare-backpressure', nargs=2, metavar=('CFG40', 'CFG100'), help='Generate a plot comparing 2 configs (for example: 40 bar and 100 bar).')
    p.add_argument('--compare-capillary', action='store_true', help='Generate a pressure-drop-vs-time comparison using the standard model and the capillary-pressure model.')
    p.add_argument('--solution-id', type=int, help='Explicit solution index from the Pareto front to use instead of weighted selection.')
    p.add_argument('--out-compare', type=str, default='pressure_drop_experimental_comp.pdf')
    p.add_argument('--robustness-test', action='store_true', help='Run NSGA-II N times (with seeds) and generate parameter histograms.')
    p.add_argument('--n-runs', type=int, default=10, help='Number of runs in the robustness test.')
    p.add_argument('--seed', type=int, default=42, help='Seed base do robustness-test (seed = base + i).')
    p.add_argument('--hist-out', type=str, default='robustness_histograms', help='Output directory for robustness-test histograms/CSV.')
    return p.parse_args()

def run_multiple_fits_and_collect_params(cfg_path: str, n_runs: int=10, seed_base: int=42, weights=(0.5, 0.2, 0.3), method='sum', out_root='robustness_runs'):
    records = []
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for i in range(n_runs):
        seed = seed_base + i
        set_seed(seed)
        cfg_local = load_config(cfg_path)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = out_root / f'{cfg_local.core_name}_seed{seed}_{timestamp}'
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_local.NPZ_PARETO = str(out_dir / f'pareto_{cfg_local.core_name}.npz')
        run_nsga2_core(cfg_local)
        data = np.load(cfg_local.NPZ_PARETO, allow_pickle=True)
        F = np.atleast_2d(data['F']).astype(float)
        X = np.atleast_2d(data['X']).astype(float)
        var_names = [str(v) for v in data['var_names']] if 'var_names' in data.files else list(VAR_NAMES)
        idx, _ = pick_by_weights(F, weights=weights, method=method)
        best = {k: float(v) for k, v in zip(var_names, X[idx])}
        krg0 = best.get('krg0', np.nan)
        fmmob = best.get('fmmob', np.nan)
        ratio = krg0 / fmmob if np.isfinite(krg0) and np.isfinite(fmmob) and (fmmob != 0) else np.nan
        rec = {'run': i, 'seed': seed, 'idx_choice': int(idx), 'J1': float(F[idx, 0]), 'J2': float(F[idx, 1]) if F.shape[1] > 1 else np.nan, 'J3': float(F[idx, 2]) if F.shape[1] > 2 else np.nan, 'ratio_krg0_fmmob': float(ratio)}
        for p in ['alpha', 'fmmob', 'SF', 'sfbet', 'krw0', 'krg0', 'nw', 'ng']:
            rec[p] = float(best.get(p, np.nan))
        records.append(rec)
    df = pd.DataFrame(records)
    return df

def save_histograms(df: pd.DataFrame, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ['ratio_krg0_fmmob', 'alpha', 'fmmob', 'SF', 'sfbet', 'krw0', 'krg0', 'nw', 'ng']
    for col in cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna().to_numpy()
        if vals.size == 0:
            continue
        plt.figure(figsize=(8, 6))
        plt.hist(vals, bins=10, edgecolor='black', alpha=0.75)
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.grid(True, linestyle=':')
        plt.tight_layout()
        plt.savefig(out_dir / f'hist_{col}.pdf', dpi=300)
        plt.close()
    df.to_csv(out_dir / 'robustness_runs_summary.csv', index=False)

def main():
    set_seed(42)
    global cfg
    args = parse_args()
    cfg = load_config(args.config)
    core_name = getattr(cfg, 'core_name', 'core')
    base_out = Path(getattr(cfg, 'OUT_DIR', 'results'))
    if args.robustness_test:
        out_dir = Path(args.hist_out)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = run_multiple_fits_and_collect_params(cfg_path=args.config, n_runs=args.n_runs, seed_base=args.seed, weights=tuple(args.weights) if args.weights else tuple(getattr(cfg, 'PESOS', (0.5, 0.2, 0.3))), method=args.method, out_root=out_dir / 'runs')
        save_histograms(df, out_dir=out_dir)
        return
    if args.npz_path and not args.run_fit:
        npz_path = Path(args.npz_path)
        if not npz_path.exists():
            raise FileNotFoundError(f'NPZ file not found: {npz_path}')
        out_dir = npz_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg.NPZ_PARETO = str(npz_path)
        log_path = None
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = base_out / f'{core_name}_{timestamp}'
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f'pareto_{core_name}.npz'
        cfg.NPZ_PARETO = str(npz_path)
        log_path = out_dir / f'pymoo_progress_{core_name}_{timestamp}.csv'
    if args.run_fit:
        run_nsga2_core(cfg, log_path=log_path)
    F, X, var_names = load_pareto_front()
    if args.compare_capillary:
        if args.weights is not None:
            weights = tuple(args.weights)
        else:
            weights = tuple(getattr(cfg, 'PESOS', (0.5, 0.2, 0.3)))
        method = args.method or getattr(cfg, 'METODO', 'sum')
        compare_capillary_pressure(cfg, out_dir=out_dir, npz_path=cfg.NPZ_PARETO, weights=weights, method=method, solution_id=args.solution_id)
        return
    if args.analysis_only:
        analysis_only(F, out_dir)
        return
    if args.weights is not None:
        weights = tuple(args.weights)
    else:
        weights = tuple(getattr(cfg, 'PESOS', (0.5, 0.2, 0.3)))
    method = args.method or getattr(cfg, 'METODO', 'sum')
    if args.compare_backpressure:
        cfg40_path, cfg100_path = args.compare_backpressure
        colors = {'40': sns.color_palette('tab10')[0], '100': sns.color_palette('tab10')[2]}
        cfg40_ref = load_config(cfg40_path)
        cfg100_ref = load_config(cfg100_path)
        shared_params = load_best_params_for_cfg(cfg40_ref, npz_path=cfg.NPZ_PARETO, weights=weights, method=method)
        t, dp_exp40_for_fmcap, _, _ = load_experimental_dp_for_cfg(cfg40_ref)
        shared_fmcap = estimate_fmcap(dp_exp40_for_fmcap, cfg40_ref.permeabilidade, cfg40_ref.vw, cfg40_ref.sigma_wg)

        def run_case(Pg_backpressure, label):
            dp_si, prod_agua_acum, prod_gas_acum, Pg_sim, Sw_sim, prod_total_acum, qw_out, qg_out, q_total_out = solve_edo(shared_params, Pg_backpressure, cfg40_ref.Swc, cfg40_ref.Sgr, cfg40_ref.vw, cfg40_ref.phi, cfg40_ref.mi_w, cfg40_ref.mi_g, cfg40_ref.permeabilidade, cfg40_ref.h_t, t, len(t), cfg40_ref.rhog_0, cfg40_ref.rhow, cfg40_ref.g, cfg40_ref.L, cfg40_ref.d, cfg40_ref.NVOL, cfg40_ref.modelo_compressibilidade, cfg40_ref.q_in, cfg40_ref.P_entry, cfg40_ref.n_pc, shared_fmcap, cfg40_ref.sigma_wg, core_name=cfg40_ref.core_name, percentiles=cfg40_ref.percentiles, fg_labels=cfg40_ref.fg_labels)
            dp_mpa = np.maximum(np.asarray(dp_si, dtype=float) / 1000000.0, 0.0)
            gas_outflow = qg_out * cfg40_ref.A_core
            return {'label': label, 'Pg': Pg_backpressure, 'dp_mpa': dp_mpa, 'Pg_sim': Pg_sim, 'Sw_sim': Sw_sim, 'qg_out_area': gas_outflow}
        t_exp40, dp_exp40 = load_experimental_curve_for_plot(cfg40_ref)
        t_exp100, dp_exp100 = load_experimental_curve_for_plot(cfg100_ref)
        cases = [run_case(cfg40_ref.Pg_teste, '$P_b$ = 4 MPa'), run_case(cfg100_ref.Pg_teste, '$P_b$ = 10 MPa')]
        bp40_mpa = cfg40_ref.Pg_teste / 1000000.0
        bp100_mpa = cfg100_ref.Pg_teste / 1000000.0
        label40 = f'{bp40_mpa:.0f} MPa'
        label100 = f'{bp100_mpa:.0f} MPa'
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_ylabel('Pressure Drop [MPa]')
        ax.set_xlabel('Time [s]')
        ax.plot(t_exp40, dp_exp40, color=colors['40'], linestyle='--', linewidth=2, label=f'$P_b$ = {label40} - Experimental')
        ax.plot(t, cases[0]['dp_mpa'], color=colors['40'], linestyle='-', linewidth=2, label=f'$P_b$ = {label40} - Simulated')
        ax.plot(t_exp100, dp_exp100, color=colors['100'], linestyle='--', linewidth=2, label=f'$P_b$ = {label100} - Experimental')
        ax.plot(t, cases[1]['dp_mpa'], color=colors['100'], linestyle='-', linewidth=2, label=f'$P_b$ = {label100} - Simulated')
        ax.grid(True, linestyle=':')
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_compare, format='pdf', dpi=300)
        plt.close(fig)
        return
    run_best_and_plots(F, X, var_names, weights=weights, method=method, out_dir=out_dir)
if __name__ == '__main__':
    main()
