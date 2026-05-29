import numpy as np
import pandas as pd
from pathlib import Path

def _coerce_numeric_col(col):
    col = col.astype(str).str.strip().str.replace(',', '.', regex=False)
    return pd.to_numeric(col, errors='coerce')

def load_experimental_dp(arq_dp_exp: Path | None, tf: float, h_t: float, permeabilidade: float, vw: float, L: float, percentiles: list, core_name: str='core16', window_size: int=150, dp_processing: str='raw', dp_preprocess_mode: str='none', dp_keep_prefix: int | None=None, dp_repeat_start: int | None=None, dp_repeat_end: int | None=None, dp_repeat_count: int | None=None, dp_keep_suffix_from: int | None=None):
    dp_exp = None
    dP_media_estacionario = None
    mu_app_estacionario = None
    t_sim = np.arange(0.0, float(tf) + 1e-12, float(h_t))
    if arq_dp_exp is None:
        print('[WARNING] ARQ_DP_EXP is not configured; running numerical simulation only.')
        return (t_sim, dp_exp, dP_media_estacionario, mu_app_estacionario)
    arq_dp_exp = Path(arq_dp_exp)
    if not arq_dp_exp.exists():
        print(f'[WARNING] ARQ_DP_EXP {arq_dp_exp} not found; running numerical simulation only.')
        return (t_sim, dp_exp, dP_media_estacionario, mu_app_estacionario)
    try:
        dados_raw = pd.read_csv(arq_dp_exp, sep='\\s*\\t\\s*', engine='python')
        dados_raw.columns = [c.strip() for c in dados_raw.columns]
    except Exception as e:
        return (t_sim, dp_exp, dP_media_estacionario, mu_app_estacionario)
    col_tempo = None
    for cand in ['Tempo (s)', 'Tempo', 'tempo', 'tempo (s)', 't']:
        if cand in dados_raw.columns:
            col_tempo = cand
            break
    col_dp = None
    for cand in ['Pressão (MPa)', 'Pressao (MPa)', 'pressão (mpa)', 'dP (MPa)', 'dp (MPa)', 'dp']:
        if cand in dados_raw.columns:
            col_dp = cand
            break
    if col_tempo is None or col_dp is None:
        raise KeyError(f'Columns not found. Available: {list(dados_raw.columns)}')
    dados = dados_raw[[col_tempo, col_dp]].copy()
    dados[col_tempo] = _coerce_numeric_col(dados[col_tempo])
    dados[col_dp] = _coerce_numeric_col(dados[col_dp])
    dados = dados.dropna(subset=[col_tempo, col_dp]).sort_values(col_tempo).reset_index(drop=True)
    dp_processing = str(dp_processing).lower()
    if dp_processing == 'precomputed_moving_average':
        dados['media_movel_MPa'] = dados[col_dp]
    elif dp_processing == 'raw':
        dados['media_movel_MPa'] = dados[col_dp]
    else:
        if dp_processing != 'moving_average':
            raise ValueError("dp_processing must be 'raw', 'moving_average', or 'precomputed_moving_average'.")
        col_para_media = col_dp
        if str(dp_preprocess_mode).lower() == 'repeat_segment':
            try:
                if None in (dp_keep_prefix, dp_repeat_start, dp_repeat_end, dp_repeat_count, dp_keep_suffix_from):
                    raise ValueError('repeat_segment preprocessing requires all repeat_* parameters.')
                dados_dp_aux_ajustados = list(dados[col_dp][:int(dp_keep_prefix)])
                dados_repeat = dados[col_dp][int(dp_repeat_start):int(dp_repeat_end)]
                vetor_replicado = np.tile(dados_repeat, int(dp_repeat_count)).tolist()
                dados_dp_aux_ajustados = dados_dp_aux_ajustados + vetor_replicado + list(dados[col_dp][int(dp_keep_suffix_from):])
                if len(dados_dp_aux_ajustados) != len(dados):
                    raise ValueError(f'Tamanho ajustado ({len(dados_dp_aux_ajustados)}) != Original ({len(dados)})')
                dados['dp_processed'] = dados_dp_aux_ajustados
                col_para_media = 'dp_processed'
            except Exception as e:
                col_para_media = col_dp
        else:
            dados['dp_processed'] = dados[col_dp]
            col_para_media = 'dp_processed'
        dados['media_movel_MPa'] = dados[col_para_media].rolling(window=window_size, min_periods=1).mean()
    tempo_final = float(tf)
    df_cut = dados[dados[col_tempo] <= tempo_final].reset_index(drop=True)
    t_exp_vals = df_cut[col_tempo].to_numpy(dtype=float)
    dp_exp_vals = df_cut['media_movel_MPa'].to_numpy(dtype=float) * 1000000.0
    if len(t_exp_vals) > 0:
        mask_inc = np.concatenate(([True], np.diff(t_exp_vals) > 0))
        t_exp_clean = t_exp_vals[mask_inc]
        dp_exp_clean = dp_exp_vals[mask_inc]
        dp_exp = np.interp(t_sim, t_exp_clean, dp_exp_clean)
    else:
        dp_exp = np.zeros_like(t_sim)
    dados['media_movel_Pa'] = dados['media_movel_MPa'] * 1000000.0
    if percentiles and len(percentiles) >= 2:
        perc_floats = [float(p) for p in percentiles]
        tempos_alvo = perc_floats[1:]
        tmax = dados[col_tempo].max()
        dP_media = []
        frac_final = 0.15
        for i, t_end_target in enumerate(tempos_alvo):
            t_start_target = perc_floats[i]
            t_end_real = min(t_end_target, tmax)
            duration = t_end_real - t_start_target
            t_corte = t_end_real - duration * frac_final
            janela = dados[(dados[col_tempo] >= t_corte) & (dados[col_tempo] <= t_end_real)]
            if len(janela) < 10:
                janela = dados[dados[col_tempo] <= t_end_real].tail(50)
            if len(janela) == 0:
                dP_media.append(np.nan)
            else:
                dP_media.append(janela['media_movel_Pa'].mean())
        dP_media_estacionario = np.array(dP_media, dtype=float)
        if float(vw) != 0 and float(L) != 0:
            mu_app_estacionario = dP_media_estacionario * float(permeabilidade) / (float(vw) * float(L))
        else:
            mu_app_estacionario = np.zeros_like(dP_media_estacionario)
    return (t_sim, dp_exp, dP_media_estacionario, mu_app_estacionario)

def estimate_fmcap(dp_exp, permeabilidade, vw, sigma_wg, fg_padrao=0.3):
    if dp_exp is None:
        fmcap = 1e-08
        return fmcap
    mu_app = dp_exp * float(permeabilidade) / (float(vw) * fg_padrao)
    min_mu_app = float(np.nanmin(mu_app))
    min_Nca = min_mu_app * (float(vw) * fg_padrao) / float(sigma_wg)
    fmcap = float(min_Nca)
    return fmcap
