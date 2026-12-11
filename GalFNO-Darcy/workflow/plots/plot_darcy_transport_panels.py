"""Page layout for manuscript transport figures.

The group figure is drawn from the original plotting arrays by
plot_darcy_transport.py. This file can also be run separately to recombine
the three saved vector PDFs that make up the overview, or to redraw the
group figure from the saved BTC summaries:
    python3 plot_darcy_transport_panels.py path/to/transport/figures
    python3 plot_darcy_transport_panels.py path/to/transport/figures --groups
"""
from argparse import ArgumentParser
from pathlib import Path


def group_comparison(cases, variances, rs, grids, summaries, xlims, ylim,
                     ensemble, paired, time_label, save, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig = plt.figure(figsize=(9.8, 10.75), layout="none")
    outer = fig.add_gridspec(4,3,left=.116,right=.965,bottom=.075,top=.891,
                             hspace=.40,wspace=.22)
    for k,c in enumerate(cases):
        row, col = divmod(k,len(rs))
        sub = outer[row,col].subgridspec(2,1,height_ratios=(1.5,1),hspace=.09)
        top = fig.add_subplot(sub[0])
        bottom = fig.add_subplot(sub[1],sharex=top)
        ensemble(top,grids[c],summaries[c],xlims[c],legend=False)
        paired(bottom,grids[c],summaries[c],xlims[c])
        top.set_yticks([0,50,100])
        bottom.set_ylim(ylim)
        bound = min(-ylim[0],ylim[1])
        bottom.set_yticks([-5,0,5] if bound>=5 else [-bound/2,0,bound/2])
        bottom.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        top.tick_params(axis="x",labelbottom=False)
        for ax in (top,bottom):
            ax.tick_params(axis="both",labelsize=9,pad=2)
            if col:
                ax.tick_params(axis="y",labelleft=False)
        if not row:
            top.set_title(f"{rs[col]} cells per " + r"$\lambda$",fontsize=11,pad=7)
        if not col:
            p, q = top.get_position(), bottom.get_position()
            fig.text(.018,(p.y1+q.y0)/2,rf"$\sigma_Y^2={variances[row]}$",
                     rotation=90,ha="center",va="center",fontsize=11)
            fig.text(.052,(p.y1+p.y0)/2,"Cumulative\narrival (%)",rotation=90,
                     ha="center",va="center",multialignment="center",fontsize=8)
            fig.text(.052,(q.y1+q.y0)/2,"GalFNO − FiPy\n(pp)",rotation=90,
                     ha="center",va="center",multialignment="center",fontsize=8)
        if not k:
            handles, labels = top.get_legend_handles_labels()
    fig.suptitle("Breakthrough and paired differences by design group",fontsize=15,y=.984)
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.53,.96),
               ncols=2,fontsize=10,frameon=False)
    fig.text(.53,.026,time_label,ha="center",fontsize=11)
    save(fig,out,"Fig08_BTC_By_Group")


def redraw_groups(out):
    """Use the saved group statistics and limits without tracking particles."""
    import json
    from types import SimpleNamespace
    import numpy as np
    from plot_darcy_transport import (CASES, VARS, RS, FIGURE_STYLE, TIME_LABEL, read_rows,
                                     tau_limit, ensemble_panel, paired_panel, save)

    setup = SimpleNamespace(**json.loads((out / "Transport_Setup.json").read_text()))
    factors = {r["case"]: float(r["tau_per_reference_time"])
               for r in read_rows(out / "Transport_Groups.csv")}
    rows = {case: [] for case in CASES}
    for r in read_rows(out / "Ensemble_BTC.csv"):
        if r["case"] in rows:
            rows[r["case"]].append(r)

    grids, summaries, xlims = {}, {}, {}
    for case, data in rows.items():
        if not data:
            raise ValueError(f"No saved BTC statistics for {case} in Ensemble_BTC.csv.")
        grid = grids[case] = np.array([float(r["tau"]) for r in data])
        fc = np.array([[float(r[f"{m}_{s}_pct"]) for r in data]
                       for s in ("mean","p05","p95") for m in ("fipy","galfno")])
        delta = [np.array([float(r[f"paired_{s}_pp"]) for r in data])
                 for s in ("mean","p05","p95")]
        summaries[case] = (*fc.reshape(3,2,len(data)), *delta)
        xlims[case] = tau_limit(setup,grid[-1],FIGURE_STYLE["group_window"]*factors[case])
    peak = max(float(np.abs(y[grids[c]<=xlims[c]]).max())
               for c in CASES for y in summaries[c][3:])
    limit = max(.01,1.08*peak)
    ylim = FIGURE_STYLE["pair_group_ylim"] or (-limit,limit)
    group_comparison(CASES,VARS,RS,grids,summaries,xlims,ylim,
                     ensemble_panel,paired_panel,TIME_LABEL,save,out)


def overview(out, stem="Fig07_Transport_Overview"):
    """Combine the three component figures without rasterising the PDF."""
    import fitz
    parts = (("a","02_Ensemble_BTC",.76),("b","04_Field_Error_CDF",1.),
             ("c","05_Matched_Pathlines_and_BTC",1.))
    out=Path(out)
    width, pad, gap, y = 720, 18, 9, 10
    docs=[]
    doc=fitz.open()
    try:
        for label,name,ratio in parts:
            src = fitz.open(out/f"{name}.pdf")
            docs.append((label,src,(width-2*pad)*ratio))
        height=sum(w * src[0].rect.height/src[0].rect.width + gap for _,src,w in docs)
        page=doc.new_page(width=width,height=height+2*y)
        for label,src,w in docs:
            h=w*src[0].rect.height/src[0].rect.width
            left=(width-w)/2
            page.show_pdf_page(fitz.Rect(left,y,left+w,y+h),src,0)
            page.insert_text((3,y+12),f"({label})",fontsize=13)
            y += h + gap
        doc.save(out/f"{stem}.pdf",garbage=4,deflate=True)
        page.get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).save(out/f"{stem}.png")
    finally:
        doc.close()
        for _, src, _ in docs:
            src.close()


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("figure_directory",type=Path)
    p.add_argument("--groups",action="store_true",help="Redraw Figure 8 from the saved BTC summaries.")
    args=p.parse_args()
    if args.groups:
        try:
            redraw_groups(args.figure_directory)
        except (OSError, KeyError, ValueError) as exc:
            p.error(f"Cannot redraw Figure 8 from the saved files: {exc}")
    else:
        overview(args.figure_directory)
