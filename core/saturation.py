import numpy as np

def water_saturation(fg, mu_app, swc, sgr, nw, kuw, muw):
    fg = np.asarray(fg, dtype=float)
    mu_app = np.asarray(mu_app, dtype=float)
    denom = kuw * mu_app
    base = muw * (1.0 - fg) / denom
    sw_free = swc + (1.0 - swc - sgr) * np.power(base, 1.0 / nw)
    return np.clip(sw_free, swc + 1e-09, 1.0 - sgr - 1e-09)

def vec_func(sw, swc, sgr, kuw, nw, kug, ng, muw, mug, fmmob, SF, sfbet, vw, perm):
    sw = np.asarray(sw, dtype=float)
    denom = 1.0 - swc - sgr
    se = (sw - swc) / denom
    krw = kuw * np.power(se, nw)
    krg = kug * np.power(1.0 - se, ng)
    mob_w = krw / muw
    mob_g = krg / mug
    Fdry = 0.5 + 1.0 / np.pi * np.arctan(sfbet * (sw - SF))
    mrf = 1.0 + fmmob * Fdry
    lt = mob_w + mob_g / mrf
    fg = mob_g / mrf / lt
    mu_app = 1.0 / lt
    dp_estim = mu_app * vw / perm
    return (fg, mu_app, dp_estim)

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
