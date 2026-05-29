from pathlib import Path
from typing import Union, Any, Dict
import ast

class Config:

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)
        for att in ['ARQ_DP_EXP', 'ARQ_BREAK', 'NPZ_PARETO']:
            if hasattr(self, att) and isinstance(getattr(self, att), str):
                setattr(self, att, Path(getattr(self, att)))
        if hasattr(self, 'q_in') and isinstance(self.q_in, str):
            if self.q_in.lower() == 'auto':
                if hasattr(self, 'vw') and hasattr(self, 'A_core'):
                    self.q_in = self.vw * self.A_core
                else:
                    raise ValueError("q_in='auto' requer vw e A_core definidos")
        for att in ['fg_labels', 'percentiles', 'PESOS', 'MULTI_WEIGHTS']:
            if hasattr(self, att):
                val = getattr(self, att)
                if isinstance(val, list):
                    if att == 'MULTI_WEIGHTS':
                        setattr(self, att, [tuple(w) for w in val])
                    else:
                        setattr(self, att, val)
        if not hasattr(self, 'core_name'):
            if hasattr(self, 'core'):
                self.core_name = self.core
            else:
                self.core_name = 'core'
        if not hasattr(self, 'j3_mode'):
            self.j3_mode = 'foam'
        if not hasattr(self, 'window_N'):
            self.window_N = 10
        if not hasattr(self, 'dp_smoothing_window'):
            self.dp_smoothing_window = 150
        if not hasattr(self, 'dp_processing'):
            self.dp_processing = 'raw'
        if not hasattr(self, 'dp_preprocess_mode'):
            self.dp_preprocess_mode = 'none'
        if not hasattr(self, 'objective_window_mode'):
            self.objective_window_mode = 'full'
        if not hasattr(self, 'breakthrough_eps'):
            self.breakthrough_eps = 1e-12
        if not hasattr(self, 'breakthrough_min_points'):
            self.breakthrough_min_points = 5
        if not hasattr(self, 'profile_plot_t_max'):
            self.profile_plot_t_max = None
        if not hasattr(self, 'profile_plot_dt'):
            self.profile_plot_dt = None
        if hasattr(self, 'percentiles') and hasattr(self, 'fg_labels'):
            if len(self.percentiles) != len(self.fg_labels) + 1:
                raise ValueError('Expected len(percentiles) = len(fg_labels) + 1.')

def parse_value(value: str) -> Any:
    value = value.strip()
    if value.lower() == 'true':
        return True
    if value.lower() == 'false':
        return False
    try:
        return ast.literal_eval(value)
    except Exception:
        return value

def load_config(arquivo_dat: Union[str, Path]) -> Config:
    caminho = Path(arquivo_dat)
    if not caminho.exists():
        raise FileNotFoundError(f'Input file not found: {caminho}')
    params: Dict[str, Any] = {}
    with caminho.open('r', encoding='utf-8') as f:
        for linha in f:
            linha = linha.strip()
            if not linha or linha.startswith('#'):
                continue
            if '=' not in linha:
                continue
            chave, valor = linha.split('=', 1)
            params[chave.strip()] = parse_value(valor)
    return Config(**params)
