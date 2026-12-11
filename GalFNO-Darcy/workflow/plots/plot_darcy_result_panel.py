#!/usr/bin/env python3
"""Build the combined Darcy field-map and streamline figure.

Run "raw" on the saved model run and original dataset for the manuscript.
"preview" redraws a review copy from the colour levels of the supplied PDFs.
"""
import argparse
from pathlib import Path
import re
import tempfile

import fitz
import matplotlib.pyplot as plt
import numpy as np

import plot_darcy_training as training


def text_lines(page):
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            yield line, "".join(span["text"] for span in line["spans"])


def limits_from_bar(page, bbox):
    """Calibrate the legacy linear colourbar from its labelled tick marks."""
    box = fitz.Rect(bbox)
    ticks = []
    for drawing in page.get_drawings():
        r = drawing["rect"]
        if (abs(r.x0 - box.x1) < .8 and 2 < r.width < 5
                and r.height < .05 and box.y0 - 1 < r.y0 < box.y1 + 1):
            ticks.append(r.y0)
    labels = []
    for line, text in text_lines(page):
        x, y = line["spans"][0]["origin"]
        if (5 < x-box.x1 < 10 and box.y0 < y < box.y1 + 5 and line["dir"] == (1.,0.)
                and re.fullmatch(r"[−-]?\d+(?:\.\d+)?", text)):
            labels.append((y, float(text.replace("−", "-"))))
    if len(ticks) != len(labels) or len(ticks) < 3:
        raise ValueError("Unexpected reference colourbar. Use raw mode for a different PDF layout.")
    coords = np.sort(ticks)
    values = np.array([z for _, z in sorted(labels)])
    a, b = np.polyfit(coords, values, 1)
    if not a < 0 or not np.allclose(a*coords+b, values, atol=2e-6):
        raise ValueError("Could not calibrate the legacy colourbar.")
    lo, hi = float(a*box.y1+b), float(a*box.y0+b)
    if abs(lo)<abs(hi)*.002:
        lo = 0.
    elif abs(lo+hi)<abs(hi)*.004:
        hi = (hi-lo)/2
        lo = -hi
    return lo, hi


def decode_levels(doc, info, shape, cmap):
    pix = fitz.Pixmap(doc, info["xref"])
    if pix.n != 3 or pix.alpha:
        raise ValueError("Expected an RGB image in the legacy field PDF.")
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    y = ((np.arange(shape[0]) + .5) * pix.height / shape[0]).astype(int)
    x = ((np.arange(shape[1]) + .5) * pix.width / shape[1]).astype(int)
    grid = rgb[y[:, None], x].reshape(-1, 3)
    palette = plt.get_cmap(cmap)(np.arange(256), bytes=True)[:, :3]
    mapping = {}
    for i, v in enumerate(palette):
        mapping.setdefault(tuple(v), []).append(i)
    try:
        idx = np.array([np.mean(mapping[tuple(v)]) for v in grid])
    except KeyError as exc:
        raise ValueError("The source colours do not match the expected palette.") from exc
    return ((idx.reshape(shape)[::-1] + .5) / 256.)


def preview_fields(source):
    """Return approximate field values and error maps from quantised PDF colours."""
    with fitz.open(source) as doc:
        if len(doc)!=1:
            raise ValueError("The preview expects a single-page legacy field plot.")
        page = doc[0]
        images = page.get_image_info(xrefs=True)
        images.sort(key=lambda d: (d["bbox"][1], d["bbox"][0]))
        grids = [d for d in images if d["width"]>3*d["height"]/2]
        if len(grids)!=9:
            raise ValueError("The preview expects the nine images in the legacy field plot.")
        percentages = []
        for line, tx in text_lines(page):
            m = re.search(r"relative error ([\d.]+)%", tx)
            if m:
                percentages.append((line["bbox"][1], float(m[1])))
        metrics = [v for _, v in sorted(percentages)]
        if len(metrics)!=3:
            raise ValueError("The legacy PDF must report all three field error values.")
        reference, pred, errors, limits = [], [], [], []
        # The originals are from the 128 x 64 manuscript grid.
        for k, shape in enumerate(((64,128), (64,129), (65,128))):
            left, middle, right = sorted(grids[3*k:3*k+3],key=lambda d:d["bbox"][0])
            options = [d for d in images if middle["bbox"][2]<d["bbox"][0]<right["bbox"][0]
                       and d["bbox"][1]<middle["bbox"][1]<d["bbox"][3]]
            if len(options)!=1:
                raise ValueError("Could not identify a legacy field colourbar.")
            lo,hi = limits_from_bar(page, options[0]["bbox"])
            limits.append((lo,hi))
            cmap = "viridis" if k==0 else "RdBu_r"
            reference.append(lo + (hi-lo)*decode_levels(doc,left,shape,cmap))
            pred.append(lo + (hi-lo)*decode_levels(doc,middle,shape,cmap))
            # The absolute-error colourbar was symmetric, so the unknown
            # scale factor cancels when we divide by the decoded error RMS.
            d = decode_levels(doc,right,shape,"RdBu_r")-.5
            errors.append(metrics[k]*d/training.rms(training.interior(d,k).ravel()))
        return reference, pred, errors, metrics, limits


def legacy_stream_clip(page):
    lines = list(text_lines(page))
    titles = [l["bbox"][3] for l,t in lines if "realization " in t and "example " in t]
    notes = [l["bbox"][1] for l,t in lines if "Initial seeds" in t or "trace ended" in t]
    if len(titles)!=1 or not notes:
        raise ValueError("Expected the original streamline title and footer. Use raw mode or the original PDF.")
    if not re.search(r"FiPy\s*·\s*21/21",page.get_text()) or not re.search(r"GalFNO\s*·\s*21/21",page.get_text()):
        raise ValueError("This preview and its caption are intended for the matched 21/21 case.")
    return fitz.Rect(page.rect.x0,titles[0]+2,page.rect.x1,min(notes)-2)


def compose(fields, streams, output, *, legacy=False):
    width, pad = 840., 11.
    span = width-2*pad
    with fitz.open(fields) as field_doc, fitz.open(streams) as stream_doc, fitz.open() as fig:
        fr = field_doc[0].rect
        sr = legacy_stream_clip(stream_doc[0]) if legacy else stream_doc[0].rect
        h_f, h_s = (span * r.height/r.width for r in (fr,sr))
        y1 = 30. + h_f
        y2 = y1 + 37.
        page=fig.new_page(width=width,height=y2+h_s+pad)
        page.insert_text((pad,19),"(a) Head and specific discharge",fontname="hebo",fontsize=13)
        page.show_pdf_page(fitz.Rect(pad,30,width-pad,y1), field_doc,0,clip=fr)
        page.insert_text((pad,y1+24),"(b) Streamlines from matched starting points",fontname="hebo",fontsize=13)
        page.show_pdf_page(fitz.Rect(pad,y2,width-pad,y2+h_s), stream_doc,0,clip=sr)
        fig.set_metadata({"title":"Matched Darcy field maps and streamlines",
                          "subject":"Archived PDF colour-level preview" if legacy else "Original saved model and fields"})
        fig.save(output,garbage=4,deflate=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    raw=sub.add_parser("raw",help="Use saved checkpoint and fields; require membership in the original test split.")
    raw.add_argument("run",type=Path)
    raw.add_argument("dataset",type=Path)
    raw.add_argument("--group",choices=training.CASES,default="var_2_r4")
    raw.add_argument("--id",type=int,default=1432)
    raw.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    raw.add_argument("--threads",type=int,default=4)
    raw.add_argument("--seed-col",type=int,default=2)
    raw.add_argument("--wall-margin",type=float,default=3.)
    prev=sub.add_parser("preview",help="Redraw from the attached legacy PDFs at their colour precision.")
    prev.add_argument("fields_pdf",type=Path)
    prev.add_argument("streamlines_pdf",type=Path)
    for p in (raw,prev):
        p.add_argument("--output",type=Path,required=True,help="Output PDF path.")
    a=parser.parse_args()
    if a.output.suffix.lower()!=".pdf":
        parser.error("--output must be a PDF path.")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    flag=a.output.with_suffix(".preview")
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        maps=d/"maps.pdf"
        if a.mode=="raw":
            index=training.SplitIndex.load(a.run,a.dataset)
            stats=training.TestStats.load(a.run,index,screened=False,targets=(1,2))
            if a.id not in stats.kept[a.group]:
                parser.error(f"{a.group} ID {a.id} is not in the original test set.")
            model=training.Predictor(a,index,stats)
            dx,dy,u=model.data.cases[a.group][2]
            ref,pred=model.batch(a.group,[a.id])
            ref,pred=([v[0]*(1 if k==0 else u) for k,v in enumerate(x)] for x in (ref,pred))
            fig=training.draw_field_map(ref,pred,dx,dy)
            fig.savefig(maps,dpi=training.FIGURE_STYLE["dpi"],bbox_inches="tight")
            plt.close(fig)
            training.streamline_plot(ref,pred,dx,dy,None,d,"streams",
                                     seed_col=a.seed_col,wall_margin=a.wall_margin)
            compose(maps,d/"streams.pdf",a.output)
            flag.unlink(missing_ok=True)
        else:
            ref,pre,err,met,lim=preview_fields(a.fields_pdf)
            fig=training.draw_field_map(ref,pre,.5,.5,errors=err,metrics=met,limits=lim)
            fig.savefig(maps,dpi=training.FIGURE_STYLE["dpi"],bbox_inches="tight")
            plt.close(fig)
            compose(maps,a.streamlines_pdf,a.output,legacy=True)
            flag.write_text("Fields redrawn from the colour levels in the supplied PDF.\n",encoding="utf-8")
            print("Preview only: rerun in raw mode for original-precision fields.")
    print(a.output.resolve())


if __name__=="__main__":
    main()
