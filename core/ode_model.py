import numpy as np
from numba import cfunc, njit
from numbalsoda import lsoda, lsoda_sig
from core.params import pval
from core.experiment_utils import build_stage_schedule

@njit
def _advance_stage_volume(V_stage0, q_in, fg, duration, V0_global, porc, epsilon):
    q_fg = q_in * fg
    if q_fg <= 0.0:
        q_fg = 1e-12
    T_first = (1.0 - porc) * V_stage0 / q_fg + epsilon
    if duration <= T_first:
        t2 = np.fmod(duration, T_first)
        return V_stage0 - q_fg * t2
    tau = duration - T_first
    T_global = (1.0 - porc) * V0_global / q_fg + epsilon
    t2 = np.fmod(tau, T_global)
    return V0_global - q_fg * t2

@njit
def _piston_state_from_schedule(t, stage_ends, fg_vals, q_in, V0, porc, epsilon):
    V_stage0 = V0
    stage_start = 0.0
    for k in range(fg_vals.shape[0]):
        fg = fg_vals[k]
        stage_end = stage_ends[k]
        if t <= stage_end:
            q_fg = q_in * fg
            if q_fg <= 0.0:
                q_fg = 1e-12
            tau = t - stage_start
            if tau < 0.0:
                tau = 0.0
            V = _advance_stage_volume(V_stage0, q_in, fg, tau, V0, porc, epsilon)
            return (fg, 1.0 - fg, q_fg, V)
        V_stage0 = _advance_stage_volume(V_stage0, q_in, fg, stage_end - stage_start, V0, porc, epsilon)
        stage_start = stage_end
    fg = fg_vals[-1]
    q_fg = q_in * fg
    if q_fg <= 0.0:
        q_fg = 1e-12
    tau = t - stage_start
    if tau < 0.0:
        tau = 0.0
    V = _advance_stage_volume(V_stage0, q_in, fg, tau, V0, porc, epsilon)
    return (fg, 1.0 - fg, q_fg, V)

@cfunc(lsoda_sig)
def model_Pg_Sw(t, PSw, dPSw, p):
    NVOL = int(p[0])
    L = p[1]
    vw = p[2]
    perm = p[3]
    phi = p[4]
    rhow = p[5]
    g = p[6]
    Swc = p[7]
    Sgr = p[8]
    Pg_teste = p[9]
    modelo_compressibilidade = int(p[10])
    krw0 = p[11]
    mi_w = p[12]
    krg0 = p[13]
    mi_g = p[14]
    rhog_0 = p[15]
    nw = p[16]
    ng = p[17]
    beta_g = p[18]
    fmmob = p[19]
    sfbet = p[20]
    SF = p[21]
    R_cyl = p[22]
    T_cyl = p[23]
    h_cyl = p[24]
    rho_in = p[25]
    v_in = p[26]
    alpha = p[27]
    P_cyl = p[28]
    A_core = p[29]
    V0 = p[30]
    porc = p[31]
    q_in = p[32]
    P_entry = p[33]
    n_pc = p[34]
    epcap = p[35]
    fmcap = p[36]
    sigma_wg = p[37]
    schedule_n = int(p[38])
    stage_ends = np.empty(schedule_n, dtype=np.float64)
    fg_vals = np.empty(schedule_n, dtype=np.float64)
    for k in range(schedule_n):
        stage_ends[k] = p[39 + k]
        fg_vals[k] = p[39 + schedule_n + k]
    extra_idx = 39 + 2 * schedule_n
    cg_override = p[extra_idx]
    decouple_piston = int(p[extra_idx + 1])
    Pg = np.empty(NVOL)
    Sw = np.empty(NVOL)
    for i in range(NVOL):
        Pg[i] = PSw[i]
        Sw[i] = PSw[NVOL + i]
    dPdt = np.zeros(NVOL)
    dSdt = np.zeros(NVOL)
    dx = L / (NVOL - 1)
    Pg_cont = Pg_teste
    denom_sw = 1.0 - Swc - Sgr
    if denom_sw <= 0.0:
        denom_sw = 1e-08
    epsilon = 0.0001
    fg_inj, fw_inj, q_fg, V_piston = _piston_state_from_schedule(t, stage_ends, fg_vals, q_in, V0, porc, epsilon)
    for i in range(NVOL):
        if Sw[i] < Swc:
            Sw[i] = Swc + 1e-07
        if Sw[i] > 1.0 - Sgr:
            Sw[i] = 1.0 - Sgr - 1e-07
        se_agua = (Sw[i] - Swc) / denom_sw
        if se_agua < 1e-08:
            se_agua = 1e-08
        if se_agua > 1.0 - 1e-08:
            se_agua = 1.0 - 1e-08
        krw = krw0 * np.power(se_agua, nw)
        mobw = krw / mi_w
        se_gas = 1.0 - se_agua
        if se_gas < 1e-08:
            se_gas = 1e-08
        if se_gas > 1.0 - 1e-08:
            se_gas = 1.0 - 1e-08
        krg = krg0 * np.power(se_gas, ng)
        F2 = 0.5 + np.arctan(sfbet * (Sw[i] - SF)) / np.pi
        u = v_in * fg_inj
        mrf_tmp = 1.0 + fmmob * F2
        mobg = krg / (mi_g * mrf_tmp)
        mobw_ = mobw
        mobg_ = mobg
        if i > 0:
            se_agua_prev = (Sw[i - 1] - Swc) / denom_sw
            if se_agua_prev < 1e-08:
                se_agua_prev = 1e-08
            if se_agua_prev > 1.0 - 1e-08:
                se_agua_prev = 1.0 - 1e-08
            krw_prev = krw0 * np.power(se_agua_prev, nw)
            mobw_ = krw_prev / mi_w
            se_gas_prev = 1.0 - se_agua_prev
            if se_gas_prev < 1e-08:
                se_gas_prev = 1e-08
            if se_gas_prev > 1.0 - 1e-08:
                se_gas_prev = 1.0 - 1e-08
            krg_prev = krg0 * np.power(se_gas_prev, ng)
            F2_prev = 0.5 + np.arctan(sfbet * (Sw[i - 1] - SF)) / np.pi
            MRF_prev = 1.0 + fmmob * F2_prev
            mobg_ = krg_prev / (mi_g * MRF_prev)
        if Sw[i] > Swc:
            se_pc = (Sw[i] - Swc) / denom_sw
            if se_pc < 1e-08:
                se_pc = 1e-08
            Pc_i = P_entry * se_pc ** (-n_pc)
        else:
            Pc_i = 0.0
        if i > 0 and Sw[i - 1] > Swc:
            se_pc_prev = (Sw[i - 1] - Swc) / denom_sw
            if se_pc_prev < 1e-08:
                se_pc_prev = 1e-08
            Pc_im1 = P_entry * se_pc_prev ** (-n_pc)
        else:
            Pc_im1 = 0.0
        if modelo_compressibilidade == 4:
            z = 1.0
            z_ = 1.0
            dzdP = 0.0
            p_here = Pg[i]
            if p_here <= 0.0:
                p_here = Pg_teste if Pg_teste > 0.0 else 1.0
            c = 1.0 / p_here - 1.0 / z * dzdP
            if cg_override > 0.0:
                c = cg_override
            p_prev = Pg[i - 1] if i > 0 else Pg[0]
            if p_prev <= 0.0:
                p_prev = p_here
            if i == 0:
                V = V_piston
                if V <= 1e-12:
                    V = 1e-12
                q_int = alpha * np.maximum(Pg[0] - Pg[1], 0.0) / Pg[0]
                term1 = -alpha * np.maximum(Pg[0] - Pg[1], 0.0)
                term2 = Pg[0] * (q_in * fg_inj)
                dPdt[0] = (term1 + term2) / V
            elif i == 1:
                m_total = q_int / A_core * (Pg[0] / Pg[1]) + v_in * fw_inj
                if decouple_piston == 1:
                    m_total = v_in
                if NVOL > 2 and Sw[2] > Swc:
                    se_pc_ip1 = (Sw[2] - Swc) / denom_sw
                    if se_pc_ip1 < 1e-08:
                        se_pc_ip1 = 1e-08
                    Pc_ip1 = P_entry * se_pc_ip1 ** (-n_pc)
                else:
                    Pc_ip1 = 0.0
                dp_cap = Pc_ip1 - Pc_i
                numerator = perm * mobw * (Pg[2] - Pg[1] - dp_cap) / dx ** 2 + z / p_here * (p_here / z * perm * mobg * (Pg[2] - Pg[1]) / dx ** 2) + m_total / dx
                denom_local = phi * (1.0 - Sw[1]) * c
                if denom_local == 0.0:
                    denom_local = 1e-12
                dPdt[1] = numerator / denom_local
                dSdt[1] = (perm * mobw * ((Pg[2] - Pg[1] - dp_cap) / dx) + v_in * fw_inj) / (phi * dx)
            elif i == NVOL - 1:
                dp_cap_i_plus = 0.0
                dp_cap_i_minus = Pc_i - Pc_im1
                numerator = perm * mobw * (Pg_cont - Pg[i] - dp_cap_i_plus) / dx ** 2 - perm * mobw_ * (Pg[i] - Pg[i - 1] - dp_cap_i_minus) / dx ** 2 + z / p_here * (p_here / z * perm * mobg * (Pg_cont - Pg[i]) / dx ** 2) - z / p_here * (p_prev / z_ * perm * mobg_ * (Pg[i] - Pg[i - 1]) / dx ** 2)
                denom_local = phi * (1.0 - Sw[i]) * c
                if denom_local == 0.0:
                    denom_local = 1e-12
                dPdt[i] = numerator / denom_local
                dSdt[i] = (perm * mobw * ((Pg_cont - Pg[i] - dp_cap_i_plus) / dx) - perm * mobw_ * ((Pg[i] - Pg[i - 1] - dp_cap_i_minus) / dx)) / (phi * dx)
            else:
                if Sw[i + 1] > Swc:
                    se_pc_ip1 = (Sw[i + 1] - Swc) / denom_sw
                    if se_pc_ip1 < 1e-08:
                        se_pc_ip1 = 1e-08
                    Pc_ip1 = P_entry * se_pc_ip1 ** (-n_pc)
                else:
                    Pc_ip1 = 0.0
                dp_cap_i_plus = Pc_ip1 - Pc_i
                dp_cap_i_minus = Pc_i - Pc_im1
                numerator = perm * mobw * (Pg[i + 1] - Pg[i] - dp_cap_i_plus) / dx ** 2 - perm * mobw_ * (Pg[i] - Pg[i - 1] - dp_cap_i_minus) / dx ** 2 + z / p_here * (p_here / z * perm * mobg * (Pg[i + 1] - Pg[i]) / dx ** 2) - z / p_here * (p_prev / z_ * perm * mobg_ * (Pg[i] - Pg[i - 1]) / dx ** 2)
                denom_local = phi * (1.0 - Sw[i]) * c
                if denom_local == 0.0:
                    denom_local = 1e-12
                dPdt[i] = numerator / denom_local
                dSdt[i] = (perm * mobw * ((Pg[i + 1] - Pg[i] - dp_cap_i_plus) / dx) - perm * mobw_ * ((Pg[i] - Pg[i - 1] - dp_cap_i_minus) / dx)) / (phi * dx)
        else:
            dPdt[i] = 0.0
            dSdt[i] = 0.0
    for i in range(NVOL):
        dPSw[i] = dPdt[i]
        dPSw[NVOL + i] = dSdt[i]

def solve_edo(params, Pg_teste, Swc, Sgr, vw, phi, mi_w, mi_g, perm, h_t, t, steps, rhog_0, rhow, g, L, d, NVOL, modelo_compressibilidade, q_in, P_entry, n_pc, fmcap, sigma_wg, core_name='core', percentiles=None, fg_labels=None, cg_override=None, decouple_piston=False):
    try:
        R_cyl = 287.0
        T_cyl = 338.15
        rho_in = 39.9
        v_in = vw
        P0_cyl = Pg_teste
        Pg_initial = np.full(NVOL, Pg_teste)
        Sw_initial = np.full(NVOL, 1.0 - Sgr - 1e-07)
        PSw_cyl_initial = np.concatenate([Pg_initial, Sw_initial])
        if percentiles is None or fg_labels is None:
            raise ValueError("solve_edo requires 'percentiles' and 'fg_labels'. Define them in the experiment config.")
        stage_ends, fg_vals = build_stage_schedule(percentiles, fg_labels)
        schedule_n = float(len(fg_vals))
        p = np.array([NVOL, L, vw, perm, phi, rhow, g, Swc, Sgr, Pg_teste, modelo_compressibilidade, pval(params, 'krw0'), mi_w, pval(params, 'krg0'), mi_g, rhog_0, pval(params, 'nw'), pval(params, 'ng'), pval(params, 'beta_g'), pval(params, 'fmmob'), pval(params, 'sfbet'), pval(params, 'SF'), R_cyl, T_cyl, 1.5, rho_in, v_in, pval(params, 'alpha'), P0_cyl, pval(params, 'A_w'), pval(params, 'V0'), pval(params, 'porc'), q_in, P_entry, n_pc, pval(params, 'epcap'), fmcap, sigma_wg, schedule_n, *stage_ends.tolist(), *fg_vals.tolist(), -1.0 if cg_override is None else float(cg_override), 1.0 if decouple_piston else 0.0], dtype=np.float64)
        if not np.isfinite(PSw_cyl_initial).all():
            raise ValueError('Initial PSw state contains NaN/Inf.')
        if not np.isfinite(p).all():
            raise ValueError('Parameter vector p contains NaN/Inf.')
        if not np.isfinite(t).all():
            raise ValueError('Time vector t contains NaN/Inf.')
        funcptr = model_Pg_Sw.address
        solution, success = lsoda(funcptr, PSw_cyl_initial, t, data=p, rtol=0.0001, atol=1e-06, mxstep=1000)
        if not success or np.any(np.isnan(solution)) or np.any(np.isinf(solution)):
            raise ValueError('Integration failed or returned invalid values.')
        Pg_sim = solution[:, :NVOL]
        Sw_sim = solution[:, NVOL:2 * NVOL]
        Sw_sim[:, -1] = np.clip(Sw_sim[:, -1], Swc + 1e-08, 1.0 - Sgr - 1e-08)
        dx = L / (NVOL - 1)
        krw0 = float(pval(params, 'krw0'))
        krg0 = float(pval(params, 'krg0'))
        nw = float(pval(params, 'nw'))
        ng = float(pval(params, 'ng'))
        fmmob = float(pval(params, 'fmmob'))
        sfbet = float(pval(params, 'sfbet'))
        SF = float(pval(params, 'SF'))
        A_core = float(pval(params, 'A_w'))
        denom_sw = 1.0 - Swc - Sgr
        if denom_sw <= 0.0:
            denom_sw = 1e-08
        se_out = (Sw_sim[:, -1] - Swc) / denom_sw
        se_out = np.clip(se_out, 1e-08, 1.0 - 1e-08)
        krw_out = krw0 * se_out ** nw
        krg_out = krg0 * (1.0 - se_out) ** ng
        mobw_out = krw_out / mi_w
        F2_out = 0.5 + np.arctan(sfbet * (Sw_sim[:, -1] - SF)) / np.pi
        MRF_out = 1.0 + fmmob * F2_out
        mobg_out = krg_out / (mi_g * MRF_out)
        dPdx_out = (Pg_teste - Pg_sim[:, -1]) / dx
        qw_out = -perm * mobw_out * dPdx_out
        qg_out = -perm * mobg_out * dPdx_out
        q_total_out = qw_out + qg_out
        pressure_diff = Pg_sim[:, 1] - Pg_sim[:, -1]
        pa = qw_out * A_core * rhow * 1000.0
        pg = qg_out * A_core * rhog_0 * 1000.0
        pt = pa + pg
        delta_t = np.diff(t, prepend=t[0])
        agua_acum_series_g = np.cumsum(pa * delta_t)
        gas_acum_series_g = np.cumsum(pg * delta_t)
        total_acum_series_g = np.cumsum(pt * delta_t)
        for name, arr in {'pressure_diff': pressure_diff, 'Pg_sim': Pg_sim, 'Sw_sim': Sw_sim, 'qw_out': qw_out, 'qg_out': qg_out, 'q_total_out': q_total_out}.items():
            if not np.isfinite(arr).all():
                raise ValueError(f'NaN/inf detectado em {name} após integração.')
        return (pressure_diff, agua_acum_series_g, gas_acum_series_g, Pg_sim, Sw_sim, total_acum_series_g, qw_out, qg_out, q_total_out)
    except Exception as e:
        T = len(t)
        pressure_diff = np.full(T, np.inf)
        agua_acum_series_g = np.full(T, np.inf)
        gas_acum_series_g = np.full(T, np.inf)
        total_acum_series_g = np.full(T, np.inf)
        Pg_dummy = np.full((T, NVOL), np.inf)
        Sw_dummy = np.full((T, NVOL), np.inf)
        qw_dummy = np.zeros(T)
        qg_dummy = np.zeros(T)
        qt_dummy = np.zeros(T)
        return (pressure_diff, agua_acum_series_g, gas_acum_series_g, Pg_dummy, Sw_dummy, total_acum_series_g, qw_dummy, qg_dummy, qt_dummy)
