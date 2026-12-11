"""Advection and first arrival using the native staggered face fluxes."""
import numpy as np

STATES = ("arrived", "time_limit", "domain_exit", "stagnation", "crossing_limit")


def face_time(z,lo,hi):
    """Time to the next reachable face; z is a fractional cell coordinate."""
    v=(1-z)*lo+z*hi
    g=hi-lo
    step=np.zeros(z.shape,dtype=np.int8)
    step[(v>0)&(hi>0)]=1
    step[(v<0)&(lo<0)]=-1
    t=np.full(z.shape,np.inf)
    m=step!=0
    if np.any(m):
        v0=v[m]
        delta=(step[m]>0).astype(float)-z[m]
        end=np.where(step[m]>0,hi[m],lo[m])
        gg=g[m]
        w=gg*delta/v0
        near=np.abs(w)<1e-6
        edge_t=np.empty_like(w)
        edge_t[near]=(delta[near]/v0[near])*(1-w[near]/2+w[near]**2/3)
        stable=(~near)&(w>-.5)&(w<1)
        edge_t[stable]=np.log1p(w[stable])/gg[stable]
        other=~(near|stable)
        edge_t[other]=(np.log(np.abs(end[other]))-np.log(np.abs(v0[other])))/gg[other]
        t[m]=np.maximum(0., edge_t)
    return t,step,v,g


def advance(z,v,g,t):
    # For the non-crossing coordinate only. Use the finite-cell analytic
    # solution of dz/dt = v + g*(z-z_initial), with a small-argument limit.
    u=g*t
    result=z.copy()
    active=v!=0
    small=active&(np.abs(u)<1e-6)
    result[small]+=v[small]*t[small]*(1+u[small]/2+u[small]**2/6)
    middle=active&(~small)&(u<600)
    result[middle]+=v[middle]/g[middle]*np.expm1(u[middle])
    big=active&(u>=600)
    result[big]+=np.sign(v[big])*np.exp(np.log(np.abs(v[big]))-np.log(g[big])+u[big])
    return np.clip(result,0.,1.)


def track(qx,qy,dx,dy,x_release,x_collect,seed_y,horizon,max_crossings,save_paths=False):
    """Return elapsed time t/t_ref and status for each particle.

    qx and qy are Darcy discharges scaled by U, on native staggered faces.
    Each cell uses linear interpolation of each normal component between
    its two opposite faces. The next crossing time is solved analytically.
    x_release and x_collect are face column indices; seed_y is in cell units.
    """
    qx=np.asarray(qx,dtype=float); qy=np.asarray(qy,dtype=float)
    ny,nx=qx.shape[0],qx.shape[1]-1
    if (qy.shape!=(ny+1,nx) or not (0<x_release<x_collect<nx)
            or not np.all(np.isfinite(qx)) or not np.all(np.isfinite(qy))):
        raise ValueError("Invalid native face arrays or release/collection columns.")
    # X and Y are in cell widths. t_ref=n_e*(x_collect-x_release)*dx/U.
    length=(x_collect-x_release)*dx
    vx=qx*(length/dx); vy=qy*(length/dy)
    n=len(seed_y)
    ix=np.full(n,x_release,dtype=int)
    iy=np.floor(seed_y).astype(int)
    zx=np.zeros(n); zy=seed_y-iy
    time=np.zeros(n); status=np.full(n,-1,dtype=np.int8)
    paths = [[(float(x_release), float(y))] for y in seed_y] if save_paths else None
    for _ in range(max_crossings):
        p=np.flatnonzero(status<0)
        if not p.size:
            break
        j=ix[p]; i=iy[p]
        tx,sx,ux,gx=face_time(zx[p],vx[i,j],vx[i,j+1])
        ty,sy,uy,gy=face_time(zy[p],vy[i,j],vy[i+1,j])
        dt=np.minimum(tx,ty)
        stuck=~np.isfinite(dt)
        late=(~stuck)&(dt>horizon-time[p])
        status[p[stuck]]=3
        status[p[late]]=1
        if save_paths and np.any(late):
            remaining = horizon-time[p[late]]
        time[p[late]]=horizon
        go=~(stuck|late)
        if save_paths and np.any(late):
            q = p[late]
            fx = advance(zx[q], ux[late], gx[late], remaining)
            fy = advance(zy[q], uy[late], gy[late], remaining)
            for particle, xx, yy in zip(q, ix[q]+fx, iy[q]+fy):
                paths[particle].append((xx, yy))
        p=p[go]; dt=dt[go]
        if not p.size:
            continue
        hx=np.isclose(tx[go],dt,rtol=5e-13,atol=0.)
        hy=np.isclose(ty[go],dt,rtol=5e-13,atol=0.)
        step_x=np.where(hx,sx[go],0)
        step_y=np.where(hy,sy[go],0)
        time[p]+=dt
        ix[p]+=step_x; iy[p]+=step_y
        zx[p[hx]]=(step_x[hx]<0).astype(float)
        zy[p[hy]]=(step_y[hy]<0).astype(float)
        zx[p[~hx]]=advance(zx[p[~hx]],ux[go][~hx],gx[go][~hx],dt[~hx])
        zy[p[~hy]]=advance(zy[p[~hy]],uy[go][~hy],gy[go][~hy],dt[~hy])
        if save_paths:
            for particle, xx, yy in zip(p, ix[p]+zx[p], iy[p]+zy[p]):
                paths[particle].append((xx, yy))
        arrived=(step_x>0)&(ix[p]==x_collect)
        exited=(ix[p]<0)|(ix[p]>=nx)|(iy[p]<0)|(iy[p]>=ny)
        status[p[exited]]=2
        status[p[arrived]]=0
    status[status<0]=4
    return (time,status,paths) if save_paths else (time,status)


def quantile_injected(arrivals,n,p):
    """First time the ECDF reaches p of injected particles, or missing."""
    index=int(np.ceil(p*n))-1
    return float(arrivals[index]) if index<len(arrivals) else None


def arrivals_of(result):
    t,s=result
    return np.sort(t[s==0])


def comparison(results,n):
    a,b=map(arrivals_of,results)
    knots=np.unique(np.r_[0.,a,b])
    f=np.searchsorted(a,knots,side="right")/n
    g=np.searchsorted(b,knots,side="right")/n
    return 100*float(np.max(np.abs(f-g)))


