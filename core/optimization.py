import os
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.termination.default import DefaultMultiObjectiveTermination
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
from pymoo.core.problem import StarmapParallelization
from pymoo.core.evaluator import Evaluator
from pymoo.decomposition.asf import ASF
from pymoo.termination.ftol import MultiObjectiveSpaceTermination
from pymoo.termination.robust import RobustTermination
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from .params import VAR_NAMES, SimpleParams
from .objectives import FitDP_MO, resid_dp_mo, water_saturation_foam_from_fg
from .data_loader import load_experimental_dp, estimate_fmcap
from .saturation import vec_func
from .ode_model import solve_edo
from .callbacks import SaveParetoCallback

class MultiCallback(Callback):

    def __init__(self, callbacks):
        super().__init__()
        self.callbacks = callbacks or []

    def notify(self, algorithm):
        for cb in self.callbacks:
            cb.notify(algorithm)

class ProgressCallbackMO(Callback):

    def __init__(self, var_names, csv_path, weights=None):
        super().__init__()
        self.var_names = list(var_names)
        self.csv_path = str(csv_path)
        self._t0 = None
        self.weights = None
        if weights is not None:
            self.weights = np.asarray(weights, dtype=float)
        csv_path = Path(self.csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not csv_path.exists():
            with csv_path.open('w', newline='') as f:
                import csv
                writer = csv.writer(f)
                header = ['gen', 'n_eval', 'time_s', 'F_proxy'] + self.var_names + ['J1', 'J2', 'J3']
                writer.writerow(header)

    def _proxy(self, F):
        if self.weights is not None:
            asf = ASF()
            return asf(F, self.weights)
        return np.sum(F, axis=1)

    def notify(self, algorithm):
        import time
        import csv
        if self._t0 is None:
            self._t0 = time.perf_counter()
        gen = getattr(algorithm, 'n_gen', np.nan)
        n_eval = getattr(getattr(algorithm, 'evaluator', None), 'n_eval', np.nan)
        dt = time.perf_counter() - self._t0
        F_pop = np.array(algorithm.pop.get('F'))
        X_pop = np.array(algorithm.pop.get('X'), dtype=float)
        proxy = self._proxy(F_pop)
        i_best = int(np.argmin(proxy))
        F_best = F_pop[i_best]
        X_best = X_pop[i_best].tolist()
        F_proxy = float(proxy[i_best])
        row = [int(gen), int(n_eval) if not np.isnan(n_eval) else '', dt, F_proxy] + X_best + F_best.tolist()
        with open(self.csv_path, 'a', newline='') as f:
            csv.writer(f).writerow(row)

def _setup_env_threads():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')

def _default_n_workers():
    try:
        n_cores = psutil.cpu_count(logical=False) or psutil.cpu_count()
    except Exception:
        n_cores = multiprocessing.cpu_count()
    return max(1, int(n_cores) - 1)

def run_nsga2_core(cfg, pop_size=50, n_gen=200, n_workers=None, seed=42, log_path=None):
    _setup_env_threads()
    core_name = getattr(cfg, 'core_name', getattr(cfg, 'core', 'core'))
    npz_path = Path(cfg.NPZ_PARETO)
    pareto_dir = npz_path.parent
    pareto_dir.mkdir(parents=True, exist_ok=True)
    if log_path is None:
        log_path = Path(f'pymoo_progress_{core_name}.csv')
    else:
        log_path = Path(log_path)
    if n_workers is None:
        n_workers = _default_n_workers()
    t, dp_exp, dP_est, mu_app_est = load_experimental_dp(getattr(cfg, 'ARQ_DP_EXP', None), cfg.tf, cfg.h_t, cfg.permeabilidade, cfg.vw, cfg.L, cfg.percentiles, core_name=core_name, window_size=getattr(cfg, 'dp_smoothing_window', 150), dp_processing=getattr(cfg, 'dp_processing', 'raw'), dp_preprocess_mode=getattr(cfg, 'dp_preprocess_mode', 'none'), dp_keep_prefix=getattr(cfg, 'dp_keep_prefix', None), dp_repeat_start=getattr(cfg, 'dp_repeat_start', None), dp_repeat_end=getattr(cfg, 'dp_repeat_end', None), dp_repeat_count=getattr(cfg, 'dp_repeat_count', None), dp_keep_suffix_from=getattr(cfg, 'dp_keep_suffix_from', None))
    if dp_exp is None:
        raise ValueError('Optimization requires ARQ_DP_EXP with experimental pressure data. Post-processing can run without it when using an existing Pareto file.')
    fmcap = estimate_fmcap(dp_exp, cfg.permeabilidade, cfg.vw, cfg.sigma_wg)
    bt_exp_cfg = getattr(cfg, 'bt_exp', float(cfg.tf) / 2.0)
    problem = FitDP_MO(A_core=cfg.A_core, Swc=cfg.Swc, Sgr=cfg.Sgr, vw=cfg.vw, phi=cfg.phi, mi_w=cfg.mi_w, mi_g=cfg.mi_g, perm=cfg.permeabilidade, h_t=cfg.h_t, t=t, rhog_0=cfg.rhog_0, rhow=cfg.rhow, g=cfg.g, L=cfg.L, d=cfg.d, NVOL=cfg.NVOL, modelo_compressibilidade=cfg.modelo_compressibilidade, q_in=cfg.q_in, P_entry=cfg.P_entry, n_pc=cfg.n_pc, fmcap=fmcap, sigma_wg=cfg.sigma_wg, dP_media_estacionario=dP_est, mu_app_estacionario=mu_app_est, dp_exp=dp_exp, Pg_teste=cfg.Pg_teste, fg_array=np.array(cfg.fg_labels, dtype=float), percentiles=cfg.percentiles, j3_mode=getattr(cfg, 'j3_mode', 'foam'), window_N=getattr(cfg, 'window_N', 10), bt_exp=bt_exp_cfg, core_name=core_name, objective_window_mode=getattr(cfg, 'objective_window_mode', 'full'), breakthrough_eps=getattr(cfg, 'breakthrough_eps', 1e-12), breakthrough_min_points=getattr(cfg, 'breakthrough_min_points', 5), j3_weights=getattr(cfg, 'j3_weights', None), model_variant=getattr(cfg, 'model_variant', 'standard'))
    problem.xl = np.array([1e-10, 10, 0.4 + 1e-07, 100, 0.0, 0.0, 0.0, 0.0], dtype=float)
    problem.xu = np.array([1e-06, 50000, 0.707 - 1e-07, 1000, 0.999999, 0.999999, 10.0, 10.0], dtype=float)
    from multiprocessing import Pool
    n_workers = 10 if n_workers is None else n_workers
    with Pool(processes=n_workers) as pool:
        runner = StarmapParallelization(pool.starmap)
        problem.elementwise_runner = runner
        algorithm = NSGA2(pop_size=pop_size, sampling=FloatRandomSampling(), eliminate_duplicates=True)
        termination = RobustTermination(MultiObjectiveSpaceTermination(tol=0.005, n_skip=5), period=5)
        progress_cb = ProgressCallbackMO(VAR_NAMES, csv_path=log_path, weights=None)
        pareto_cb = SaveParetoCallback(out_dir=pareto_dir, every=10, prefix=core_name)
        callback = MultiCallback([progress_cb, pareto_cb])
        res = minimize(problem, algorithm, termination=termination, seed=seed, callback=callback, save_history=False, verbose=True)
    F = np.asarray(res.F, dtype=float)
    X = np.asarray(res.X, dtype=float)
    np.savez_compressed(npz_path, F=F, X=X, var_names=np.array(VAR_NAMES))
    cols_F = [f'J{i + 1}' for i in range(F.shape[1])]
    df_front = pd.DataFrame(np.hstack([F, X]), columns=cols_F + list(VAR_NAMES))
    df_front.to_csv(pareto_dir / 'pareto_solutions.csv', index=False)
    return res
