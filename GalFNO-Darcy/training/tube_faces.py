"""Hrvoje's two-edge tube resistance algorithm, adapted to native FV faces.

Core stepping and resistance integration adapted from gal_fno_streamtube_one.py.
External arrays use [y,x]. Its trace routine uses [x,y] internally.
"""
import numpy as np

LX, LY, DX, DY = 64., 32., .5, .5
DS = .25 * min(DX, DY)
MAX_IT = int(8 * max(LX, LY) / DS)


def _sample(field, x, y, nxp, nyp, ox=.5, oy=.5):
    # Stagger offsets: conductivity (1/2,1/2), qx (0,1/2), qy (1/2,0).
    gx = np.clip(x/DX - ox, 0., field.shape[0]-1.)
    gy = np.clip(y/DY - oy, 0., field.shape[1]-1.)
    ix = np.minimum(gx.astype(np.int32), field.shape[0]-2)
    iy = np.minimum(gy.astype(np.int32), field.shape[1]-2)
    tx, ty = gx-ix, gy-iy
    return ((1-tx)*(1-ty)*field[ix,iy] + tx*(1-ty)*field[ix+1,iy]
            + (1-tx)*ty*field[ix,iy+1] + tx*ty*field[ix+1,iy+1])


def _reflect(y):
    y = np.where(y < 0.0, -y, y)
    y = np.where(y > LY, 2.0 * LY - y, y)
    return np.clip(y, 0.0, LY)


def _direction(qx, qy, sense):
    speed = np.hypot(qx, qy)
    slow = speed < 1e-10
    ux = np.zeros_like(speed)
    uy = np.zeros_like(speed)
    ok = ~slow
    ux[ok] = sense * qx[ok] / speed[ok]
    uy[ok] = sense * qy[ok] / speed[ok]
    return ux, uy, slow


def _clip_step(x, ux):
    step = np.full(x.shape, DS)
    dist = np.full(x.shape, np.inf)
    hit_w = ux < -1e-8
    dist[hit_w] = -x[hit_w] / ux[hit_w]
    hit_e = ux > 1e-8
    dist[hit_e] = (LX - x[hit_e]) / ux[hit_e]
    return np.clip(np.minimum(step, dist), 0.0, DS)


def _advance(yg, qx, qy, x, y, sense):
    nxp, nyp = yg.shape
    uxq, uyq = _sample(qx, x, y, nxp, nyp, 0., .5), _sample(qy, x, y, nxp, nyp, .5, 0.)
    ux, uy, slow = _direction(uxq, uyq, sense)
    xh = np.clip(x + 0.5 * DS * ux, 0.0, LX)
    yh = _reflect(y + 0.5 * DS * uy)
    ux2, uy2, slow2 = _direction(
        _sample(qx, xh, yh, nxp, nyp, 0., .5), _sample(qy, xh, yh, nxp, nyp, .5, 0.), sense,
    )
    step = _clip_step(x, ux2)
    x2 = np.clip(x + step * ux2, 0.0, LX)
    y2 = _reflect(y + step * uy2)
    return x2, y2, slow | slow2


def _still(x, sense):
    if sense < 0:
        return x > 1e-7
    return x < LX - 1e-7


def _cross(yg, xa, ya, xb, yb, tx, ty):
    nxp, nyp = yg.shape
    xm = 0.5 * (xa + xb)
    ym = 0.5 * (ya + yb)
    y0 = np.clip(_sample(yg, xa, ya, nxp, nyp), -40.0, 40.0)
    ym_v = np.clip(_sample(yg, xm, ym, nxp, nyp), -40.0, 40.0)
    y1 = np.clip(_sample(yg, xb, yb, nxp, nyp), -40.0, 40.0)
    k0, km, k1 = np.exp(y0), np.exp(ym_v), np.exp(y1)
    segx, segy = xb - xa, yb - ya
    wseg = np.hypot(segx, segy)
    w_perp = np.abs(segx * ty - segy * tx)
    simpson = (wseg / 6.0) * (k0 + 4.0 * km + k1)
    scale = np.ones_like(wseg)
    ok = wseg > 1e-12
    scale[ok] = w_perp[ok] / wseg[ok]
    return simpson * scale


def _resist(yg, qx, qy, sense):
    """Resistance integral ds / integral(exp(Y) dn) for one direction."""
    nxp, nyp = yg.shape
    xs = (np.arange(nxp)+.5) * DX
    ys = (np.arange(nyp)+.5) * DY
    x0, y0 = np.meshgrid(xs, ys, indexing="ij")
    x = x0.ravel()
    y = y0.ravel()
    n = x.size
    x_lo, x_hi = x.copy(), x.copy()
    y_lo = np.clip(y - 0.5 * DY, 0.0, LY)
    y_hi = np.clip(y + 0.5 * DY, 0.0, LY)
    acc = np.zeros(n)
    active_lo = _still(x_lo, sense)
    active_hi = _still(x_hi, sense)
    for _ in range(MAX_IT):
        if not np.any(active_lo | active_hi):
            break
        x_lo2, y_lo2 = x_lo.copy(), y_lo.copy()
        x_hi2, y_hi2 = x_hi.copy(), y_hi.copy()
        if np.any(active_lo):
            idx = np.flatnonzero(active_lo)
            xn, yn, slow = _advance(yg, qx, qy, x_lo[idx], y_lo[idx], sense)
            x_lo2[idx], y_lo2[idx] = xn, yn
            active_lo[idx] = _still(xn, sense) & ~slow
        if np.any(active_hi):
            idx = np.flatnonzero(active_hi)
            xn, yn, slow = _advance(yg, qx, qy, x_hi[idx], y_hi[idx], sense)
            x_hi2[idx], y_hi2[idx] = xn, yn
            active_hi[idx] = _still(xn, sense) & ~slow
        moved = np.hypot(x_lo2 - x_lo, y_lo2 - y_lo) + np.hypot(x_hi2 - x_hi, y_hi2 - y_hi)
        idx = np.flatnonzero(moved > 1e-12)
        if idx.size:
            xa, ya = x_lo[idx], y_lo[idx]
            xb, yb = x_hi[idx], y_hi[idx]
            xa2, ya2 = x_lo2[idx], y_lo2[idx]
            xb2, yb2 = x_hi2[idx], y_hi2[idx]
            m0x, m0y = 0.5 * (xa + xb), 0.5 * (ya + yb)
            m1x, m1y = 0.5 * (xa2 + xb2), 0.5 * (ya2 + yb2)
            ds = np.hypot(m1x - m0x, m1y - m0y)
            qxm = _sample(qx, m0x, m0y, nxp, nyp, 0., .5)
            qym = _sample(qy, m0x, m0y, nxp, nyp, .5, 0.)
            speed = np.hypot(qxm, qym)
            tx = np.zeros_like(speed)
            ty = np.zeros_like(speed)
            ok = speed > 1e-10
            tx[ok] = qxm[ok] / speed[ok]
            ty[ok] = qym[ok] / speed[ok]
            int0 = _cross(yg, xa, ya, xb, yb, tx, ty)
            int1 = _cross(yg, xa2, ya2, xb2, yb2, tx, ty)
            usable = ds > 1e-12
            int_avg = np.maximum(0.5 * (int0 + int1), 1e-8)
            acc[idx[usable]] += ds[usable] / int_avg[usable]
        x_lo, y_lo, x_hi, y_hi = x_lo2, y_lo2, x_hi2, y_hi2
    reached = ~_still(x_lo, sense) & ~_still(x_hi, sense)
    return acc.reshape(nxp, nyp), reached.reshape(nxp, nyp)


def straight(y):
    """Cell-centred row-integral head and slopes for (..., y, x)."""
    r = np.exp(-np.clip(y.astype(float), -40., 40.))
    running = DX*(np.cumsum(r,axis=-1)-.5*r)
    total = DX*r.sum(axis=-1,keepdims=True)
    return np.stack((1-running/total, -r/total, np.zeros_like(r)),axis=-3).astype(np.float32)


def worker(task):
    y0, qx0, qy0 = task
    y, qx, qy = (a.T.astype(float) for a in task)
    west, okw = _resist(y, qx, qy, -1)
    east, oke = _resist(y, qx, qy, 1)
    total = west + east
    xs = (np.arange(y.shape[0])+.5)*DX
    ys = (np.arange(y.shape[1])+.5)*DY
    xx, yy = np.meshgrid(xs,ys,indexing="ij")
    nxp,nyp = y.shape
    ux0 = _sample(qx, xx, yy, nxp, nyp, 0., .5)
    uy0 = _sample(qy, xx, yy, nxp, nyp, .5, 0.)
    ux,uy,slow = _direction(ux0,uy0,1)
    intk = _cross(y, xx, np.maximum(0,yy-.5*DY), xx, np.minimum(LY,yy+.5*DY), ux,uy)
    good = okw & oke & ~slow & (total > 1e-12) & (intk > 1e-10)
    geo = straight(y0)
    vals = (1-west[good]/total[good], -ux[good]/(intk[good]*total[good]),
            -uy[good]/(intk[good]*total[good]))
    g = np.stack(np.where(good)[::-1])
    for band,value in zip(geo,vals):
        band[g[0],g[1]] = value
    return geo, float(np.mean(good))


def worker_on_grid(dx, dy, y, qx, qy):
    """Grid adapter for the included reference implementation.

    The functions above are the earlier two-edge tracer. The exact
    archived run should use its original tube_faces.py.
    """
    global LX, LY, DX, DY, DS, MAX_IT
    ny, nx = y.shape
    if (ny < 2 or nx < 2 or not np.isfinite([dx, dy]).all()
            or min(dx, dy) <= 0 or qx.shape != (ny, nx + 1)
            or qy.shape != (ny + 1, nx)):
        raise ValueError("Incompatible cell or staggered face grid.")
    # Each worker process handles one field at a time. Restore the original
    # constants so mixed-grid calls have no state carryover.
    saved = LX, LY, DX, DY, DS, MAX_IT
    try:
        DX, DY = float(dx), float(dy)
        LX, LY = nx * DX, ny * DY
        DS = .25 * min(DX, DY)
        MAX_IT = int(8 * max(LX, LY) / DS)
        return worker((y, qx, qy))
    finally:
        LX, LY, DX, DY, DS, MAX_IT = saved
