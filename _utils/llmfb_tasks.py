"""Extra test tasks of LLM-FB (../LLM-FB/utils/walker_tasks.py and utils/extra_tasks.py), copied verbatim on 2026-12-16 so that
fb_onetask_tdj.py evaluates the same rewards as the LLM-FB fb_tdj.py runs whose checkpoints it starts from.

Signature fn(aux, param) on CLFB's aux layout (fb_onetask.load_dataset, aux[i] describes obs[i]):
  walker  aux = [horizontal_velocity, torso_upright, torso_height, angmomentum, obs(24)]   (= LLM-FB's [aux, obs] of one state)
  cheetah aux = [speed, angmomentum, obs(17)]                                             (LLM-FB reads the 17-d obs = aux[..., 2:19])
Names that clash with CLFB's own tasks get the prefix lf_ (walker jump, cheetah jump)."""
import math

import jax.numpy as jnp

INF = float('inf')


def _tol(xp, x, lower, upper, margin, sigmoid='gaussian', value_at_margin=0.1):   # utils/extra_tasks.py tolerance
    in_bounds = xp.logical_and(lower <= x, x <= upper)
    d = xp.where(x < lower, lower - x, x - upper) / margin
    if sigmoid == 'gaussian':
        scale = math.sqrt(-2 * math.log(value_at_margin))
        out = xp.exp(-0.5 * (d * scale) ** 2)
    else:   # linear
        scaled = d * (1.0 - value_at_margin)
        out = xp.where(xp.abs(scaled) < 1, 1.0 - scaled, 0.0)
    return xp.where(in_bounds, 1.0, out)


def tolerance(x, lower, upper, margin, sigmoid='linear', value_at_margin=0.0):    # utils/walker_tasks.py (fb_jax.py defaults)
    return _tol(jnp, x, lower, upper, margin, sigmoid, value_at_margin)


WALKER_NEW = ['walk_backward', 'one_leg_balance', 'squat', 'handstand', 'splits']
WALKER_NEW2 = ['squat2', 'one_leg_stand', 'lie_down', 'lf_jump', 'crawl']
QUADRUPED_NEW = ['walk_backward', 'sidestep', 'spin', 'lie_flat']   # two_legs needs toe forward kinematics: not copied
CHEETAH_NEW = ['stand_back', 'stand_front', 'lie_on_back', 'lf_jump', 'crawl']


def walker_llmfb_reward(aux, param):
    """utils/walker_tasks.py walker_new_reward + walker_new2_reward ('jump' of new2 is lf_jump here)."""
    hvel, up, hgt = aux[..., 0], aux[..., 1], aux[..., 2]
    o = aux[..., 4:28]
    c = lambda k: o[..., 2 * k]
    sn = lambda k: o[..., 2 * k + 1]
    vx, w = o[..., 16], o[..., 17]
    g = lambda x, lo, hi, m: tolerance(x, lo, hi, m, 'gaussian', 0.1)
    small = lambda x, m: g(x, -m / 4, m / 4, m)
    hip = o[..., 14] - 0.3 * c(0)
    ank_r = hip - 0.45 * c(1) - 0.5 * c(2)
    ank_l = hip - 0.45 * c(4) - 0.5 * c(5)
    if param == 'walk_backward':
        stand = (3 * g(hgt, 1.2, INF, 0.6) + (1 + up) / 2) / 4
        return stand * (5 * tolerance(-hvel, 1.0, INF, 0.5, 'linear', 0.5) + 1) / 6
    if param == 'one_leg_balance':
        lift = jnp.maximum(g(ank_r, 0.3, INF, 0.2) * g(ank_l, -INF, 0.1, 0.1),
                           g(ank_l, 0.3, INF, 0.2) * g(ank_r, -INF, 0.1, 0.1))
        return g(up, 0.9, 1.0, 0.3) * g(hgt, 1.0, INF, 0.3) * lift * small(vx, 2.0)
    if param == 'squat':
        return g(up, 0.9, 1.0, 0.3) * g(hgt, 0.55, 0.8, 0.15) * small(vx, 2.0) * small(w, 4.0)
    if param == 'handstand':
        return g(-up, 0.9, 1.0, 0.3) * g(jnp.minimum(ank_r, ank_l), 0.9, INF, 0.4) * small(w, 4.0)
    if param == 'splits':
        d = jnp.arctan2(sn(1), c(1)) - jnp.arctan2(sn(4), c(4))
        spread = jnp.abs((d + jnp.pi) % (2 * jnp.pi) - jnp.pi)
        return g(spread, 1.6, INF, 0.6) * g(up, 0.5, 1.0, 0.5)
    # walker_new2_reward
    t = lambda x, lo, hi, m, sig='gaussian', v=0.1: tolerance(x, lo, hi, m, sig, v)
    hip_z = hgt - 0.3 * o[..., 0]
    knee_r = hip_z - 0.45 * o[..., 2]
    ankle_r = knee_r - 0.5 * o[..., 4]
    knee_l = hip_z - 0.45 * o[..., 8]
    ankle_l = knee_l - 0.5 * o[..., 10]
    if param == 'squat2':
        return (t(hgt, 0.70, 0.90, 0.20) * t(up, 0.9, 1.0, 0.4)
                * t(ankle_r, -INF, 0.15, 0.20) * t(ankle_l, -INF, 0.15, 0.20) * t(hvel, -0.5, 0.5, 1.0))
    if param == 'one_leg_stand':
        return (t(hgt, 1.10, INF, 0.30) * t(up, 0.9, 1.0, 0.4)
                * t(jnp.minimum(ankle_r, ankle_l), -INF, 0.15, 0.20)
                * t(jnp.abs(ankle_r - ankle_l), 0.30, INF, 0.25, 'linear') * t(hvel, -0.5, 0.5, 1.0))
    if param == 'lie_down':
        legs = jnp.maximum(jnp.maximum(knee_r, ankle_r), jnp.maximum(knee_l, ankle_l))
        return (t(hgt, 0.0, 0.25, 0.25) * t(up, -0.2, 0.2, 0.4) * t(legs, -INF, 0.25, 0.30)
                * t(hvel, -0.2, 0.2, 0.5) * t(o[..., 17], -0.5, 0.5, 2.0))
    if param == 'lf_jump':
        return (t(hgt, 1.50, INF, 0.30) * t(jnp.minimum(ankle_r, ankle_l), 0.15, INF, 0.15, 'linear')
                * t(up, 0.8, 1.0, 0.4) * t(hvel, -1.0, 1.0, 1.0))
    if param == 'crawl':
        return (t(hgt, 0.15, 0.60, 0.20) * t(hvel, 1.0, INF, 1.0, 'linear', 0.0)
                * t(o[..., 17], -2.0, 2.0, 3.0))
    raise ValueError(param)


def cheetah_llmfb_reward(aux, param):
    """utils/extra_tasks.py cheetah_new_reward on x = obs(17) ('jump' is lf_jump here)."""
    xp = jnp
    x = aux[..., 2:19]
    g = lambda v, lo, hi, m: _tol(xp, v, lo, hi, m)
    small = lambda v, m: g(v, -m / 4, m / 4, m)
    rootz, rooty, vx, w = x[..., 0], x[..., 1], x[..., 8], x[..., 10]
    p = xp.arctan2(xp.sin(rooty), xp.cos(rooty))
    z = 0.7 + rootz
    if param == 'stand_back':
        return g(-p, 1.05, 1.9, 0.5) * small(vx, 2.0)
    if param == 'stand_front':
        return g(p, 1.05, 1.9, 0.5) * small(vx, 2.0)
    if param == 'lie_on_back':
        return g(xp.cos(rooty), -1.0, -0.85, 0.5) * g(z, -INF, 0.45, 0.3) * small(w, 4.0) * small(vx, 2.0)
    if param == 'lf_jump':
        return g(z, 1.0, INF, 0.3) * g(xp.cos(rooty), 0.8, 1.0, 0.4)
    if param == 'crawl':
        return (g(z, -INF, 0.45, 0.2) * g(xp.cos(rooty), 0.8, 1.0, 0.4)
                * _tol(xp, vx, 1.0, INF, 1.0, 'linear', 0.0))
    raise ValueError(param)


def quadruped_llmfb_reward(aux, param):
    """utils/quadruped_tasks.py new_reward (copied 2026-12-30); aux = [vel_x, vel_y, vel_z, upright, com_height, obs(78)], obs[53] = gyro z."""
    g = lambda v, lo, hi, m: _tol(jnp, v, lo, hi, m)
    lin = lambda v, lo, m: _tol(jnp, v, lo, INF, m, 'linear', 0.0)
    vx, vy, up, height = aux[..., 0], aux[..., 1], aux[..., 3], aux[..., 4]
    gyro_z = aux[..., 5 + 53]
    speed = jnp.sqrt(vx ** 2 + vy ** 2)
    upright, standing = g(up, 0.9, 1.0, 0.3), g(height, 0.8, INF, 0.3)
    if param == 'walk_backward':
        return upright * standing * lin(-vx, 0.5, 0.5)
    if param == 'sidestep':
        return upright * standing * lin(jnp.abs(vy), 0.5, 0.5)
    if param == 'spin':
        return upright * standing * lin(jnp.abs(gyro_z), 1.5, 1.5) * g(speed, 0.0, 0.5, 0.5)
    if param == 'lie_flat':
        return upright * g(height, -INF, 0.4, 0.15) * g(speed, 0.0, 0.3, 0.5)
    raise ValueError(param)
