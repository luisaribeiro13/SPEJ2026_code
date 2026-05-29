import numpy as np
from pathlib import Path
from datetime import datetime
from pymoo.core.callback import Callback

class SaveParetoCallback(Callback):

    def __init__(self, out_dir, every=10, prefix='pareto'):
        super().__init__()
        self.every = int(every)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix

    def notify(self, algorithm):
        gen = algorithm.n_gen
        if gen % self.every != 0:
            return
        pop = algorithm.opt
        F = pop.get('F')
        X = pop.get('X')
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        fname = self.out_dir / f'{self.prefix}_gen{gen:05d}_{ts}.npz'
        np.savez_compressed(fname, F=F, X=X, gen=gen)
