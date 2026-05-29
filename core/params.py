import numpy as np
VAR_NAMES = ['alpha', 'fmmob', 'SF', 'sfbet', 'krw0', 'krg0', 'nw', 'ng']

class _Param:
    __slots__ = ('value',)

    def __init__(self, value):
        self.value = float(value)

    def __repr__(self):
        return f'{self.value!r}'

    def __float__(self):
        return self.value

class SimpleParams(dict):

    def __setitem__(self, k, v):
        super().__setitem__(k, v if isinstance(v, _Param) else _Param(v))

    def __repr__(self):
        items = ', '.join((f'{k}={float(v)!r}' for k, v in self.items()))
        return f'SimpleParams({items})'

def pval(params, key: str) -> float:
    v = params[key]
    try:
        return float(getattr(v, 'value', v))
    except Exception:
        return float(v)
