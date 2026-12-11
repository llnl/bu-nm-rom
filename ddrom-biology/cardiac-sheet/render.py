"""Render the 21 equilibria and 20 cubic spline frames to GIF and PNG, and MP4 when ffmpeg is present."""
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.collections import LineCollection
from PIL import Image
import numpy as np
from benchmark import validate, rel
from coarse_steps import reconstruct
from sheet import Sheet, run, tri, S, PEAK, coordinates, fibers, wave, gradients

INK, MUTED, BLUE, TEAL, CORAL = "#112E46", "#455F73", "#265DA0", "#00786E", "#CE4D28"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "font.size": 11,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#AEC1CB"})
base = Path("runs")
out = base/"coarse"
out.mkdir(exist_ok=True)
report = json.loads((base/"results.json").read_text())
study = json.loads((base/"coarse_steps.json").read_text())
rows = study["models"]
m = {"full": rows["full_1"], "fine": rows["sampled_1"], "coarse": rows["sampled_2"]["cubic"]}
n = report["n"]
with np.load(base/"states.npz") as archive:
    full, phases = archive["full"], archive["phases"]
assert n == study["n"] and len(phases) == 41
np.testing.assert_allclose(phases, study["phases"])
with np.load(base/"fit.npz") as z:
    model = Sheet(n, z["T"], report["edge_modes"], (z["ids"], z["weights"]))
states, rec, _ = run(model, phases[::2])
assert max(res for _, res in rec) < 1e-9
assert len(states) == rows["sampled_2"]["solved_frames"] == 21
reduced = reconstruct(np.asarray(states), 2, "cubic")
np.testing.assert_allclose(reduced[::2], states, atol=1e-11, rtol=0)
strain, _, f = validate(full, model)
pred_strain, det, g = validate(reduced, model)
weight = np.sqrt(np.bincount(tri.ravel()))[:, None]
metrics = dict(displacement=rel(full*weight, reduced*weight),
               fiber_strain=rel(strain, pred_strain), reaction=rel(f, g), min_det=det)
for key, value in metrics.items():
    np.testing.assert_allclose(value, m["coarse"][key], rtol=1e-6, atol=1e-11)
del strain, pred_strain
peak = np.linalg.norm(full, axis=-1).max()
frames = len(full)
time = np.linspace(0, 1, frames)
step = n*S
Y, X = np.mgrid[0:step+1, 0:step+1]/step
xy = np.stack([X, Y], axis=-1)
cxy = (xy[:-1, :-1]+xy[1:, 1:])/2
strain_cmap = LinearSegmentedColormap.from_list("fiber", ["#102E67","#2167AC","#58ACCB","#B5DFE4","#FAF9F1","#F5B578","#CD4826","#832448"], N=256)
active_cmap = LinearSegmentedColormap.from_list("tension", ["#ECF2F4","#BDDCD7","#52B6AC","#008779","#00564F"])
err_cmap = plt.get_cmap("magma")
worst = max(np.linalg.norm(u-v, axis=-1).max() for u,v in zip(full, reduced))/peak
errnorm = SymLogNorm(linthresh=.003, vmin=0, vmax=max(.35, 100*worst), base=10)
summary = dict(frames=frames, full_solves=frames, hyper_reduced_solves=len(states),
               interpolation="cubic spline", interpolated_frames=frames-len(states),
               median_seconds={k: row["median"] for k,row in m.items()},
               speedup=m["coarse"]["speedup"], relative_errors={k: metrics[k] for k in
               ("displacement", "fiber_strain", "reaction")}, min_det=det,
               max_nodal_error_over_peak=worst)
(out/"animation.json").write_text(json.dumps(summary, indent=2)+"\n")
mag = 4
fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")

def label(x, y, text, size, color=INK, bold=False, **kw):
    return fig.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal", **kw)

def to_grid(v):
    # Use one copy of each shared edge. Conformity was checked in benchmark.py.
    a = v.reshape(n,n,S+1,S+1,2)
    b = np.empty_like(xy)
    for j in range(n):
        for i in range(n):
            b[j*S:(j+1)*S+1,i*S:(i+1)*S+1] = a[j,i]
    return b

def fiber_strain(u):
    # Triangle centroid fiber directions as in the solver. Average each pair for display.
    a,b = fibers(coordinates(n))
    F = gradients(u)
    e = np.hypot(F[...,0]*a+F[...,1]*b, F[...,2]*a+F[...,3]*b)-1
    return 100*e.reshape(n,n,2,S,S).mean(2).transpose(0,2,1,3).reshape(step,step)

def draw(i):
    fig.clear()
    label(.037, .927, "A contraction wave in a myocardial sheet", 26, bold=True)
    label(.038, .881, f"{n} × {n} patches   /   41 full FEM solves   /   21 hyper-reduced solves + 20 cubic spline frames   /   displacement {mag}×", 14, MUTED)
    label(.963,.93, f"Frame {i+1:02d} of {frames}",16,TEAL,True,ha="right")
    label(.963,.884,f"Normalized time  {time[i]:.3f}",13,MUTED,ha="right")
    left = [.036, .278, .520, .762]
    width = .202
    u,v = to_grid(full[i]), to_grid(reduced[i])
    err = 100*np.linalg.norm(u-v,axis=-1)/peak
    for j, (title, desc) in enumerate([
        ("Activation", "Relative tension and fiber direction"),
        ("Full FEM", "Fiber strain (%)"),
        ("Hyper-reduced DD-FEM", "Fiber strain (%)  ·  " + ("Solved" if i%2 == 0 else "Cubic spline")),
        ("Displacement error", "% of peak FEM displacement")]):
        cx = left[j]+width/2
        label(cx,.814,title,15.5,INK,True,ha="center")
        label(cx,.779,desc,11.6,MUTED,ha="center")
        ax = fig.add_axes([left[j]-.008, .368, width+.016, (width+.016)*16/9])
        ax.set(xlim=(-.065,1.065), ylim=(-.065,1.065), aspect='equal')
        ax.axis('off')
        if j==0:
            im=ax.pcolormesh(X,Y,wave(cxy,phases[i])/PEAK,cmap=active_cmap,vmin=0,vmax=1)
            p=np.linspace(.054,.946,12)
            z=np.stack(np.meshgrid(p,p),axis=-1).reshape(-1,2)
            d=.032*np.stack(fibers(z), axis=-1)
            lines=np.stack([z-d,z+d],axis=1)
            ax.add_collection(LineCollection(lines,colors='#194D52',linewidths=3,alpha=.55))
            ax.add_collection(LineCollection(lines,colors='white',linewidths=1.45))
            ticks=[0,.5,1]
        elif j<3:
            points=xy+mag*(u if j==1 else v)/n
            xx,yy=points.transpose(2,0,1)
            eps=fiber_strain(full[i] if j==1 else reduced[i])
            im=ax.pcolormesh(xx,yy,eps,cmap=strain_cmap,vmin=-9,vmax=6.75)
            line=points[::S*2]
            lines=list(line)+list(points.transpose(1,0,2)[::S*2])
            ax.add_collection(LineCollection(lines,colors=INK,linewidths=.46,alpha=.52))
            ax.add_collection(LineCollection([points[0],points[-1],points[:,0],points[:,-1]],colors=INK,linewidths=1))
            ax.plot([0,0],[0,1],color=INK,lw=3)
            ticks=[-9,-6,-3,0,3,6]
        else:
            im=ax.pcolormesh(X,Y,err,cmap=err_cmap,norm=errnorm,shading="gouraud")
            ticks=[0,.003,.03,.3] + ([1] if worst >= .01 else [])
        cb=fig.colorbar(im,cax=fig.add_axes([left[j]+.004,.349,width-.008,.012]),orientation='horizontal',ticks=ticks)
        cb.outline.set_visible(False)
        cb.ax.minorticks_off()
        cb.ax.set_xticklabels([f"{x:g}" for x in ticks])
        cb.ax.tick_params(length=2,labelsize=10,pad=4)
    label(.037,.249,"Right-edge reaction force",15,INK,True)
    label(.267,.251,"Full FEM",11.5,BLUE,True)
    label(.333,.251,"●   DD-FEM solves",11.5,CORAL,True)
    label(.445,.251,"◆  Spline",11.5,TEAL,True)
    ax=fig.add_axes([.067,.080,.43,.139])
    ax.plot(time,f,color=BLUE,lw=2.5)
    ax.scatter(time[::2],g[::2],s=24,c=CORAL,edgecolors="white",linewidths=.5,zorder=3)
    ax.axvline(time[i],lw=1.2,color=INK,alpha=.55)
    ax.scatter(time[i],g[i],s=105,c=TEAL if i%2 else CORAL,marker="D" if i%2 else "o",edgecolors="white",linewidths=1.6,zorder=5,clip_on=False)
    ax.set(xlim=(0,1),ylim=(0,1.12*max(f)),xlabel='Normalized time')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.28)
    ax.tick_params(labelsize=10)
    label(.547,.249,"Median online time",15,INK,True)
    label(.964,.249,f"{len(m['full']['seconds'])} runs per method",11.5,MUTED,ha="right")
    for j,(key,title,col) in enumerate([("full","Full FEM (41)",BLUE),("fine","Hyper-reduced (41)","#63889C"),("coarse","Hyper-reduced (21)",TEAL)]):
        y0=.194-j*.05
        label(.547,y0,title,12.3,col,True)
        t=m[key]["median"]
        bar=fig.add_axes([.691,y0-.001,.153*t/m["full"]["median"],.018])
        bar.set_facecolor(col)
        bar.set_xticks([]);bar.set_yticks([])
        bar.spines[:].set_visible(False)
        label(.907,y0,f"{t:.3f} s",12,INK,ha="right")
        label(.964,y0,"1.00×" if not j else f"{m[key]['speedup']:.2f}×",12,col,True,ha="right")
    label(.547,.036,f"21 solves  ·  Relative errors    {metrics['displacement']:.3%} displacement   /   {metrics['fiber_strain']:.3%} strain   /   {metrics['reaction']:.3%} force",10.7,MUTED)
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())


if __name__=="__main__":
    import sys
    folder=out/"frames"
    folder.mkdir(exist_ok=True)
    preview=frames//2
    if "--preview" in sys.argv:
        draw(preview).save(out/"preview.png")
        sys.exit()
    if "--encode-only" not in sys.argv:
        for i in range(frames):
            im=draw(i)
            im.save(folder/f"{i:03d}.png")
            if i==preview:
                im.save(out/"preview.png")
    images=[]
    for i in range(frames):
        im=Image.open(folder/f"{i:03d}.png").resize((1120,630), Image.Resampling.LANCZOS)
        images.append(im.quantize(240, dither=Image.Dither.NONE))
    images[0].save(out/"wave.gif",save_all=True,append_images=images[1:],duration=180,loop=0,disposal=1)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg","-y","-loglevel","error","-framerate","50/9","-i",str(folder/"%03d.png"),
                        "-frames:v",str(frames),"-pix_fmt","yuv420p","-c:v","libx264","-crf","16",
                        "-movflags","+faststart",str(out/"wave.mp4")],check=True)
