"""Summarise the resamples written by p1_refit_bootstrap.py (run it as: python p1_refit_bootstrap.py 0 110; python p1_refit_bootstrap.py 1 110)."""
import json,glob,numpy as np
z=np.array(sum((json.load(open(f)) for f in sorted(glob.glob('out/refit2_*.json'))),[])); d=z[:,0]-z[:,1]; pc=lambda x:[round(float(np.percentile(x,q)),2) for q in(2.5,50,97.5)]
r={'n':len(z),'f1':pc(z[:,0]),'mean':round(float(z[:,0].mean()),3),'flag':pc(z[:,1]),'diff':pc(d),'share_below_flag':round(float((d<0).mean()),2)}; print(r); json.dump(r,open('out/refit.json','w'))
