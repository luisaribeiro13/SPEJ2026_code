import numpy as np
from pymoo.core.problem import ElementwiseProblem
from .params import SimpleParams, VAR_NAMES, pval
from .ode_model import solve_edo as solve_edo_standard
from .saturation import water_saturation, vec_func
from .experiment_utils import detect_breakthrough_time
from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2
from core.callbacks import SaveParetoCallback
from matplotlib import pyplot as plt

def jump_time_auto(t, q, frac=0.5, eps=1e-30, tmin=None, tmax=None):
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = np.isfinite(t) & np.isfinite(q)
    if tmin is not None:
        mask &= t >= tmin
    if tmax is not None:
        mask &= t <= tmax
    t, q = (t[mask], q[mask])
    if t.size < 2:
        return (np.nan, -1, {'reason': 'not_enough_points'})
    order = np.argsort(t)
    t, q = (t[order], q[order])
    u, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    q_mean = np.bincount(inv, weights=q) / cnt
    t_u, q_u = (u, q_mean)
    q_pos = np.maximum(q_u, eps)
    logq = np.log10(q_pos)
    dlog = np.diff(logq)
    i = int(np.argmax(dlog))
    max_jump = dlog[i]
    if max_jump <= 0:
        return (np.nan, -1, {'reason': 'no_positive_jump', 'max_jump_decades': float(max_jump)})
    log_target = logq[i] + float(frac) * max_jump
    denom = logq[i + 1] - logq[i]
    alpha = 0.0 if denom == 0 else (log_target - logq[i]) / denom
    alpha = float(np.clip(alpha, 0.0, 1.0))
    t_jump = t_u[i] + alpha * (t_u[i + 1] - t_u[i])
    info = {'t1': float(t_u[i]), 't2': float(t_u[i + 1]), 'q1': float(q_u[i]), 'q2': float(q_u[i + 1]), 'max_jump_decades': float(max_jump), 'alpha': alpha}
    return (float(t_jump), i, info)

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
    target = (1.0 - fg) * vt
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

def build_equal_fg_weights(t_arr, percentiles, eps=1e-12):
    t_arr = np.asarray(t_arr, dtype=float)
    p = np.asarray(percentiles, dtype=float)
    p = np.unique(p)
    if p.size < 2:
        return np.ones_like(t_arr, dtype=float)
    w = np.zeros_like(t_arr, dtype=float)
    for k in range(len(p) - 1):
        t0, t1 = (p[k], p[k + 1])
        mask = (t_arr >= t0 - eps) & (t_arr < t1 - eps)
        nk = int(np.sum(mask))
        if nk > 0:
            w[mask] = 1.0 / nk
    if np.any(w == 0.0):
        w[w == 0.0] = 1.0
    return w

def resid_dp_mo(params, dp_exp, Pg_teste, Swc, Sgr, vw, phi, mi_w, mi_g, perm, h_t, t, steps, rhog_0, rhow, g, L, d, NVOL, modelo_compressibilidade, q_in, P_entry, n_pc, fmcap, sigma_wg, A_core, dP_media_estacionario, mu_app_estacionario, fg_array, percentiles, bt_exp, j3_mode='window', window_N=10, core_name='core16', objective_window_mode='full', breakthrough_eps=1e-12, breakthrough_min_points=5, j3_weights=None, model_variant='standard', eps_norm=1e-12, breakthrough_thr=5e-10):
    try:
        t_full = np.asarray(t, dtype=float)
        dp_exp_full = np.asarray(dp_exp, dtype=float)
        if str(objective_window_mode).lower() == 'first_stage' and len(percentiles) >= 2:
            tf = float(percentiles[1])
            mask_sim = t_full <= tf + 1e-09
            t_sim = t_full[mask_sim]
            dp_exp_sim = dp_exp_full[mask_sim]
            if t_sim.size < 5 or dp_exp_sim.size != t_sim.size:
                print('[WARNING] The reduced window for core18 became invalid; using the full t vector.')
                t_sim = t_full
                dp_exp_sim = dp_exp_full
        else:
            t_sim = t_full
            dp_exp_sim = dp_exp_full
        solve_fn = solve_edo_capillary if str(model_variant).lower() == 'capillary' else solve_edo_standard
        dp_estim, prod_agua_acum, prod_gas_acum, Pg_sim, Sw_sim, prod_total_acum, qw_out, qg_out, q_total_out = solve_fn(params, Pg_teste, Swc, Sgr, vw, phi, mi_w, mi_g, perm, h_t, t_sim, len(t_sim), rhog_0, rhow, g, L, d, NVOL, modelo_compressibilidade, q_in, P_entry, n_pc, fmcap, sigma_wg, core_name=core_name, percentiles=percentiles, fg_labels=fg_array)
        dp_estim = np.asarray(dp_estim, dtype=float)
        if np.any(~np.isfinite(dp_estim)) or np.any(~np.isfinite(dp_exp_sim)) or len(dp_estim) != len(dp_exp_sim):
            raise ValueError(f'Invalid data (NaN/Inf or mismatched sizes) in the simulation window (len(dp_estim)={len(dp_estim)}, len(dp_exp_sim)={len(dp_exp_sim)})')
        dp_estim_use = dp_estim
        dp_exp_use = dp_exp_sim
        e1 = (dp_estim_use - dp_exp_use).astype(float)
        denom1 = float(np.linalg.norm(dp_exp_use) + eps_norm)
        J1 = float(np.linalg.norm(e1) / denom1)
        qg_out = np.asarray(qg_out, dtype=float)
        t_bt = t_sim
        qg_bt = qg_out
        if len(t_bt) == 0 or len(t_bt) != len(qg_bt):
            raise ValueError(f'Janela de tempo inconsistente em J2 (len(t_bt)={len(t_bt)}, len(qg_bt)={len(qg_bt)})')
        q_g_out = qg_bt * A_core
        bt_sim = detect_breakthrough_time(t_bt, q_g_out, threshold=breakthrough_eps, min_consecutive=breakthrough_min_points)
        if bt_exp is None or float(bt_exp) <= 0.0:
            J2 = 0.0
        else:
            denom2 = abs(bt_exp)
            J2 = abs(bt_sim - bt_exp) / denom2 if np.isfinite(bt_sim) else 1000.0
        if dP_media_estacionario is None or mu_app_estacionario is None:
            return np.array([J1, J2, 1000.0], dtype=float)
        fmmob = float(pval(params, 'fmmob'))
        SF = float(pval(params, 'SF'))
        sfbet = float(pval(params, 'sfbet'))
        kuw = float(pval(params, 'krw0'))
        nw = float(pval(params, 'nw'))
        kug = float(pval(params, 'krg0'))
        ng = float(pval(params, 'ng'))
        fg_array = np.asarray(fg_array, dtype=float)
        dP_media_estacionario = np.asarray(dP_media_estacionario, dtype=float)
        mu_app_estacionario = np.asarray(mu_app_estacionario, dtype=float)
        if fg_array.shape[0] != dP_media_estacionario.shape[0]:
            raise ValueError('fg_array e dP_media_estacionario têm comprimentos diferentes.')
        if j3_mode == 'foam':
            sw = water_saturation_foam_from_fg(fg_array, Swc, Sgr, kuw, nw, kug, ng, fmmob, SF, sfbet, mi_w, mi_g, vt=1.0)
            _, mu_app_estim, dP_grad_estim = vec_func(sw, Swc, Sgr, kuw, nw, kug, ng, mi_w, mi_g, fmmob, SF, sfbet, vw, perm)
            dP_estim_fg = dP_grad_estim * L
        elif j3_mode == 'window':
            percentiles = list(percentiles)
            if len(percentiles) != fg_array.shape[0] + 1:
                raise ValueError("Para j3_mode='window', espera-se len(percentiles) = len(fg_array)+1.")
            tempos_alvo = percentiles[1:]
            dp_media = []
            N = int(window_N)
            for tempo in tempos_alvo:
                idx = np.where(t_full < float(tempo))[0]
                if len(idx) < N:
                    dp_media.append(np.nan)
                    continue
                idx_ultimos = idx[-N:]
                try:
                    dp_vals = dp_estim[idx_ultimos]
                except IndexError:
                    dp_media.append(np.nan)
                    continue
                dp_media.append(np.mean(dp_vals))
            dP_estim_fg = np.array(dp_media, dtype=float)
        else:
            raise ValueError(f"j3_mode inválido: {j3_mode} (use 'foam' ou 'window')")
        e3 = (dP_estim_fg - dP_media_estacionario).astype(float)
        denom3 = float(np.linalg.norm(dP_media_estacionario) + eps_norm)
        weights = np.ones_like(e3, dtype=float)
        try:
            idx_max = int(np.argmax(mu_app_estacionario))
        except Exception:
            idx_max = 0
        if 0 <= idx_max < weights.size:
            if idx_max - 1 >= 0:
                weights[idx_max - 1] = 0.2
            weights[idx_max] = 0.3 if j3_mode == 'foam' else 0.6
            if idx_max + 1 < weights.size:
                weights[idx_max + 1] = 0.2
        if j3_weights is not None:
            custom_weights = np.asarray(j3_weights, dtype=float)
            if custom_weights.shape != weights.shape:
                raise ValueError('j3_weights must have the same length as fg_array.')
            weights = custom_weights
        J3 = float(np.linalg.norm(weights * e3) / denom3)
        J = np.array([J1, J2, J3], dtype=float)
        if np.any(~np.isfinite(J)):
            J = np.array([10000000000.0, 10000000000.0, 10000000000.0], dtype=float)
        return J
    except Exception as e:
        return np.array([10000000000.0, 10000000000.0, 10000000000.0], dtype=float)

class FitDP_MO(ElementwiseProblem):

    def __init__(self, A_core, Swc, Sgr, vw, phi, mi_w, mi_g, perm, h_t, t, rhog_0, rhow, g, L, d, NVOL, modelo_compressibilidade, q_in, P_entry, n_pc, fmcap, sigma_wg, dP_media_estacionario, mu_app_estacionario, dp_exp, Pg_teste, fg_array, percentiles, bt_exp, j3_mode='foam', window_N=10, core_name='core16', objective_window_mode='full', breakthrough_eps=1e-12, breakthrough_min_points=5, j3_weights=None, model_variant='standard', A_w=None, porc=0.01, V0=0.00048079, beta_g=1.0, epcap=0.0, centers=None):
        if centers is None:
            centers = {'fmmob': 5779.802865735406, 'SF': 0.41176330235915976, 'sfbet': 966.4210884996293, 'ng': 0.0008978217250648777, 'krg0': 0.665557743272682, 'nw': 2.262291891425161, 'krw0': 0.665557743272682}
        self.A_core = float(A_core)

        def make_bounds(Swc, Sgr, alpha_bounds=(1e-15, 1e-12), f_scale=(0.2, 8.0), f_unit=(0.2, 8.0), f_exp=(0.2, 8.0)):
            f_s_lo, f_s_hi = f_scale
            f_u_lo, f_u_hi = f_unit
            f_e_lo, f_e_hi = f_exp

            def around(val, flo, fhi, lo_abs=None, hi_abs=None):
                lo = val * flo
                hi = val * fhi
                if lo_abs is not None:
                    lo = max(lo, lo_abs)
                if hi_abs is not None:
                    hi = min(hi, hi_abs)
                if hi < lo:
                    lo, hi = (min(lo, hi), max(lo, hi))
                return (lo, hi)
            bounds = {}
            bounds['alpha'] = alpha_bounds
            bounds['fmmob'] = around(centers['fmmob'], f_s_lo, f_s_hi, lo_abs=1e-12)
            bounds['sfbet'] = around(centers['sfbet'], f_s_lo, f_s_hi, lo_abs=1e-12)
            SF_lo, SF_hi = around(centers['SF'], f_u_lo, f_u_hi, lo_abs=0.0, hi_abs=1.0)
            SF_lo = max(SF_lo, float(Swc))
            SF_hi = min(SF_hi, 1.0 - float(Sgr))
            bounds['SF'] = (SF_lo, SF_hi)
            bounds['krw0'] = around(centers['krw0'], f_u_lo, f_u_hi, lo_abs=1e-06, hi_abs=0.999999)
            bounds['krg0'] = around(centers['krg0'], f_u_lo, f_u_hi, lo_abs=1e-06, hi_abs=0.999999)
            bounds['nw'] = around(centers['nw'], f_e_lo, f_e_hi, lo_abs=1e-06)
            bounds['ng'] = around(centers['ng'], f_e_lo, f_e_hi, lo_abs=1e-06)
            xl = np.array([bounds[name][0] for name in VAR_NAMES], dtype=float)
            xu = np.array([bounds[name][1] for name in VAR_NAMES], dtype=float)
            assert np.all(xu > xl), f'Limites inválidos: {list(zip(VAR_NAMES, xl, xu))}'
            return (xl, xu, bounds)
        xl, xu, bounds = make_bounds(Swc=float(Swc), Sgr=float(Sgr))
        super().__init__(n_var=len(VAR_NAMES), n_obj=3, xl=xl, xu=xu)
        self.fixed = dict(A_w=A_core if A_w is None else A_w, porc=porc, V0=V0, beta_g=beta_g, epcap=epcap)
        self.call_args = (dp_exp, Pg_teste, Swc, Sgr, vw, phi, mi_w, mi_g, perm, h_t, t, len(t), rhog_0, rhow, g, L, d, NVOL, modelo_compressibilidade, q_in, P_entry, n_pc, fmcap, sigma_wg, self.A_core, dP_media_estacionario, mu_app_estacionario, fg_array, percentiles, bt_exp, j3_mode, window_N, core_name, objective_window_mode, breakthrough_eps, breakthrough_min_points, j3_weights, model_variant)

    def _evaluate(self, x, out, *args, **kwargs):
        cur = {k: v for k, v in zip(VAR_NAMES, x)}
        cur.update(self.fixed)
        params_like = SimpleParams()
        for k, v in cur.items():
            params_like[k] = v
        J = resid_dp_mo(params_like, *self.call_args)
        out['F'] = J
