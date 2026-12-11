"""Drawing helpers for paired Darcy fields and parity plots."""
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from darcy_particle_tracking import track
from darcy_plot_common import plt, save


STREAM_SEEDS = 21
STREAM_HORIZON = 1e4
STREAM_MAX_CROSSINGS = 4096


def interior(a,k):
    return (a, a[...,1:-1], a[...,1:-1,:])[k]


def rms(a):
    return np.sqrt(np.mean(np.asarray(a,dtype=float)**2))


def within(x, y):
    return 100*np.linalg.norm((y-x).ravel())/max(np.linalg.norm(x.ravel()),1e-12)


def array_extent(shape, dx, dy, k):
    ny,nx=shape
    if k == 1:
        return (-.5*dx,(nx-.5)*dx,0,ny*dy)
    if k == 2:
        return (0,nx*dx,-.5*dy,(ny-.5)*dy)
    return (0,nx*dx,0,ny*dy)


def field_plots(case, split, slot, row, reference, pred, dx, dy, out, *,
                stream_only=False, seed_col=2, wall_margin=3.):
    folder=f"{split}_{slot:02d}"
    stem=f"{case}_id{row+1:05d}"
    maps=out/"Field_maps"/folder
    streams=out/"Field_streamlines"/folder
    streams.mkdir(parents=True,exist_ok=True)
    title=f"{split.capitalize()} example {slot} · {case} · realization {row+1}"
    if not stream_only:
        maps.mkdir(parents=True,exist_ok=True)
        field_map(reference,pred,dx,dy,title,maps,f"05_fields_{stem}")
    streamline_plot(reference,pred,dx,dy,title,streams,f"06_streamlines_{stem}",
                    seed_col=seed_col,wall_margin=wall_margin)


def field_map(reference,pred,dx,dy,title,out,stem):
    fig,axs=plt.subplots(3,3,figsize=(13.2,7.8),layout="constrained")
    for k,(ref,pre) in enumerate(zip(reference,pred)):
        ext=array_extent(ref.shape,dx,dy,k)
        lim=float(max(np.max(abs(ref)),np.max(abs(pre)),1e-12))
        if k==0:
            vmin,vmax,cmap=min(0,float(ref.min()),float(pre.min())),max(1,lim),"viridis"
        else:
            vmin,vmax,cmap=-lim,lim,"RdBu_r"
        for j,m in enumerate((ref,pre)):
            map_=axs[k,j].imshow(m,origin="lower",extent=ext,interpolation="nearest",
                                  vmin=vmin,vmax=vmax,cmap=cmap)
        fig.colorbar(map_,ax=list(axs[k,:2]),shrink=.82,label=("Head" if not k else "Face flux"))
        err=pre-ref
        top=max(np.max(abs(err)),1e-12)
        im=axs[k,2].imshow(err,origin="lower",extent=ext,interpolation="nearest",
                           cmap="RdBu_r",vmin=-top,vmax=top)
        fig.colorbar(im,ax=axs[k,2],shrink=.82)
        axs[k,0].set_ylabel(("Head",r"$q_x$",r"$q_y$")[k]+r" · $y$")
        axs[k,2].set_title(f"Prediction − FiPy · relative error {within(interior(ref,k),interior(pre,k)):.2f}%")
    axs[0,0].set_title("FiPy"); axs[0,1].set_title("GalFNO")
    for ax in axs[-1]: ax.set_xlabel("x")
    fig.suptitle(title)
    save(fig,out,stem)


def stream_paths(qx,qy,dx,dy,seed_col,seed_y,q_scale):
    """End each forward trace at its first crossing of the actual east face."""
    ny,nx=qx.shape[0],qx.shape[1]-1
    # The transport tracker requires an interior collection face. A dummy
    # column makes the physical outlet interior to its bookkeeping grid.
    # An eastward crossing ends the trace before the dummy values are used.
    x=np.pad(np.asarray(qx,dtype=float)/q_scale,((0,0),(0,1)),mode="edge")
    y=np.pad(np.asarray(qy,dtype=float)/q_scale,((0,0),(0,1)),mode="edge")
    _,status,paths=track(x,y,dx,dy,seed_col,nx,seed_y,STREAM_HORIZON,
                         STREAM_MAX_CROSSINGS,save_paths=True)
    return status,paths


def segment_speeds(points,qx,qy):
    """Evaluate the same face interpolation used by the tracker, at midpoints."""
    mid=.5*(points[:-1]+points[1:])
    ny,nx=qx.shape[0],qx.shape[1]-1
    j=np.clip(np.floor(mid[:,0]).astype(int),0,nx-1)
    i=np.clip(np.floor(mid[:,1]).astype(int),0,ny-1)
    x,y=mid[:,0]-j,mid[:,1]-i
    return np.hypot((1-x)*qx[i,j]+x*qx[i,j+1],(1-y)*qy[i,j]+y*qy[i+1,j])


def streamline_plot(reference,pred,dx,dy,title,out,stem,*,seed_col=2,wall_margin=3.):
    ny,nx=reference[0].shape
    if not (0<seed_col<nx and 0<wall_margin<ny/2):
        raise ValueError(f"Streamline seed column and wall margin are outside the {nx} × {ny} grid.")
    fig,axs=plt.subplots(1,2,figsize=(11,3.6),sharex=True,sharey=True,layout="constrained")
    vectors=[(qx,qy) for _,qx,qy in (reference,pred)]
    # The maximum over each cell's four corners bounds the displayed speeds.
    speed_max=max(float(np.hypot(np.maximum(abs(qx[:,:-1]),abs(qx[:,1:])),
                                 np.maximum(abs(qy[:-1,:]),abs(qy[1:,:]))).max()) for qx,qy in vectors)
    norm=plt.Normalize(0,max(speed_max,1e-12))
    cmap=plt.get_cmap("viridis")
    scale=max(float(np.mean(abs(reference[1][:,0]))),1e-12)
    seeds_y=np.linspace(wall_margin,ny-wall_margin,STREAM_SEEDS)
    spacing=np.array([dx,dy])
    for ax,(qx,qy),panel in zip(axs,vectors,("FiPy","GalFNO")):
        status,paths=stream_paths(qx,qy,dx,dy,seed_col,seeds_y,scale)
        for path,state in zip(paths,status):
            points=np.asarray(path)
            physical=points*spacing
            if len(points)>1:
                segments=np.stack([physical[:-1],physical[1:]],axis=1)
                lengths=np.linalg.norm(np.diff(physical,axis=0),axis=1)
                valid=lengths>0
                speed=segment_speeds(points,qx,qy)
                lines=LineCollection(segments[valid],cmap=cmap,norm=norm,
                                     linewidths=.85,capstyle="round")
                lines.set_array(speed[valid])
                ax.add_collection(lines)
                vertices=np.r_[0.,np.cumsum(lengths)]
                total=vertices[-1]
                if total>2*min(dx,dy):
                    a,b=.5*total-.75*min(dx,dy),.5*total+.75*min(dx,dy)
                    start=[np.interp(a,vertices,physical[:,d]) for d in range(2)]
                    end=[np.interp(b,vertices,physical[:,d]) for d in range(2)]
                    k=np.clip(np.searchsorted(vertices,.5*total,side="right")-1,0,len(speed)-1)
                    ax.annotate("",end,start,arrowprops=dict(arrowstyle="-|>",lw=.85,
                                color=cmap(norm(speed[k])),mutation_scale=7,shrinkA=0,shrinkB=0))
            if state!=0:
                ax.scatter(*physical[-1],marker="x",s=15,color="#D55E00",
                           linewidths=1,clip_on=False,zorder=5)
        ax.scatter(np.full(STREAM_SEEDS,seed_col*dx),seeds_y*dy,s=5,c=".4",zorder=4)
        ax.set(xlabel="x",title=f"{panel} · {np.count_nonzero(status==0)}/{STREAM_SEEDS} reach east",
               aspect="equal",xlim=(0,nx*dx),ylim=(0,ny*dy))
        for spine in ax.spines.values():
            spine.set_visible(True)
    axs[0].set_ylabel("y")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axs,label="Discharge magnitude")
    fig.suptitle(title)
    fig.supxlabel(f"Initial seeds (dots): x = {seed_col} Δx, at least {wall_margin:g} Δy from north/south walls\n"
                  "×: trace ended without reaching the east boundary",fontsize=9)
    save(fig,out,stem)


def linear_fit(xf,yf):
    """Compute OLS from centered sums without a BLAS matrix multiplication."""
    if xf.size<2 or xf.shape!=yf.shape or not (np.isfinite(xf).all() and np.isfinite(yf).all()):
        raise ValueError("Regression requires paired finite reference and predicted values.")
    xm,ym=xf.mean(),yf.mean()
    a,b=xf-xm,yf-ym
    sxx=np.sum(np.square(a),dtype=np.float64)
    syy=np.sum(np.square(b),dtype=np.float64)
    if sxx<=0 or syy<=0:
        raise ValueError("Regression slope and R² require nonconstant fields.")
    slope=np.sum(a*b,dtype=np.float64)/sxx
    intercept=ym-slope*xm
    r2=1-np.sum(np.square(b-slope*a),dtype=np.float64)/syy
    if not np.isfinite([slope,intercept,r2]).all():
        raise ValueError("Non-finite regression result.")
    return slope,intercept,r2


def parity(ax,x,y,k):
    xf=np.asarray(x,dtype=np.float64).ravel()
    yf=np.asarray(y,dtype=np.float64).ravel()
    slope,intercept,r2=linear_fit(xf,yf)
    if not k:
        lo,hi=min(0.,xf.min(),yf.min()),max(1.,xf.max(),yf.max())
    else:
        lo=min(np.percentile(xf,.5),np.percentile(yf,.5))
        hi=max(np.percentile(xf,99.5),np.percentile(yf,99.5),lo+1e-12)
    counts,xe,ye=np.histogram2d(xf,yf,bins=85,range=((lo,hi),(lo,hi)))
    ax.pcolormesh(xe,ye,np.ma.masked_less_equal(counts.T,0),cmap="viridis",
                  norm=LogNorm(vmin=1,vmax=max(2,counts.max())),shading="flat",rasterized=True)
    ax.plot([lo,hi],[lo,hi],"--",color="0.45",lw=.85,label="1:1")
    ax.plot([lo,hi],[intercept+slope*lo,intercept+slope*hi],
            color="#D55E00",lw=.85,label="OLS")
    ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal")
    ax.text(.03,.97,f"slope {slope:.6f}\nfit $R^2$ {r2:.6f}",transform=ax.transAxes,
            va="top",fontsize=7,bbox=dict(facecolor="white",edgecolor="none",alpha=.86))
    return [slope,intercept,r2,len(xf),float(counts.sum()/len(xf))]


