"""Figures that replace tables (same numbers), both papers."""
import json,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'figure.dpi':300,'savefig.bbox':'tight'})
B,O,G,P,GR='#2f6fc4','#c8651b','#3d8b4f','#7a4fb5','#8a94a3'; P1='out/'; P2='out/'
exec(open('p1_setup.py',encoding='utf8').read())
# ---- P1 ranking curves
L=dict(zip(('random','device','vendor'),np.load('out/lr_scores.npy'))); xs=np.linspace(0,1,101)
def curve(P):
    out=[]
    for p in P:
        o=np.argsort(-p,kind='stable'); c=np.cumsum(wt[o])/wt.sum(); rc=np.cumsum(wt[o]*y[o])/(wt*y).sum(); out.append(np.interp(xs,np.r_[0,c],np.r_[0,rc]))
    return np.mean(out,0)
fig,ax=plt.subplots(figsize=(3.4,2.15))
for s,n,c,ls in(('random','Random folds',B,'-'),('device','New device',G,'-'),('vendor','New manufacturer',O,'-')):
    cv=curve(L[s]); ax.plot(100*xs,100*cv,color=c,lw=1.7,ls=ls,label=f'{n} (AUC {json.load(open("out/p1x_a.json"))["ranking"][s]["auc_cap"]:.2f})'); print(s,[round(float(cv[i]),2) for i in(10,20,30)])
ax.plot([0,100],[0,100],color=GR,lw=.8,ls=':',label='Random picking'); kx=100*(wt*kw).sum()/wt.sum(); ky=100*(wt*kw*y).sum()/(wt*y).sum(); ax.plot(kx,ky,marker='*',ms=9,color='#222',ls='none',label='Keyword rule'); print('kw',kx,ky)
ax.set_xlabel('Share of reports read, highest score first (%)'); ax.set_ylabel('Wrong-result reports found (%)'); ax.set_xlim(0,100); ax.set_ylim(0,102); ax.yaxis.grid(True,color='#e3e3e3',lw=.5); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=6.5,loc='lower right'); fig.savefig(P1+'p1_ranking.png'); plt.close(fig)
# ---- P1 companies
pv=json.load(open('out/codes_results.json'))['per_vendor']; want=[('labstyle','Glucose meter'),('biomerieux','Microbe ID'),('heartflow','Coronary flow'),('beckman','Blood cell\ncounter')]; d={q['v']:q for q in pv}
fig,ax=plt.subplots(figsize=(3.4,2.0)); w=.26
for j,(k,n,c) in enumerate((('rand','TF-IDF, random folds',B),('vend','TF-IDF, company held out',O),('vec','Word vectors, company held out',GR))):
    vals=[d[u][k]['f1'] for u,_ in want]; xb=np.arange(4)+(j-1)*w; ax.bar(xb,vals,w*.92,color=c,label=n)
    for a,b_ in zip(xb,vals): ax.text(a,b_+.02,f'{b_:.2f}',ha='center',fontsize=6.2,color=c if c!=GR else '#555')
ax.set_xticks(range(4)); ax.set_xticklabels([f'{n}\n{d[u]["pos"]} of {d[u]["n"]}' for u,n in want],fontsize=6.6); ax.set_ylim(0,1.12); ax.set_yticks([0,.5,1]); ax.set_ylabel('F1'); ax.legend(frameon=False,fontsize=6.3,loc='lower center',bbox_to_anchor=(.5,1.0),ncol=2,columnspacing=.8,handlelength=1.2); ax.tick_params(axis='x',length=0); fig.savefig(P1+'p1_companies.png'); plt.close(fig); print([(u,d[u]['n'],d[u]['pos'],d[u]['rand']['f1'],d[u]['vend']['f1'],d[u]['vec']['f1']) for u,_ in want])
# ---- P1 fixed test + time split
x=json.load(open('out/x_a.json')); t=json.load(open('out/time.json')); fig,(a1,a2)=plt.subplots(1,2,figsize=(3.45,2.05),gridspec_kw={'width_ratios':[1.15,1],'wspace':.42})
bars=[('Other makers\nonly',x['A_capped']['out'],GR),('Tested makers\nadded',x['A_capped']['in'],B),('No report of\nthe maker',x['B_multi_product_makers']['neither'],GR),('Its other\nproducts',x['B_multi_product_makers']['other products'],O),('The tested\nproducts',x['B_multi_product_makers']['same product'],B)]; xp=[0,1,2.5,3.5,4.5]
for xi,(n,(m,lo,hi),c) in zip(xp,bars): a1.bar(xi,m,.8,color=c); a1.errorbar(xi,m,yerr=[[m-lo],[hi-m]],color='#222',lw=.8,capsize=2); a1.text(xi,hi+.03,f'{m:.2f}',ha='center',fontsize=6.5)
a1.set_xticks(xp); a1.set_xticklabels([b_[0] for b_ in bars],fontsize=5.3,rotation=90); a1.set_ylim(0,1.15); a1.set_yticks([0,.5,1]); a1.set_ylabel('F1, capped'); a1.set_title('(a) Fixed test',fontsize=7.5); a1.axvline(1.75,color='#ccc',lw=.6); a1.tick_params(axis='x',length=0)
gr=[('All','all'),('Known\ndevices','known'),('New device,\nknown maker','new device known maker'),('New\nmaker','new maker')]; fl=[.289,.181,.369,.5]
for j,(k,n,c) in enumerate((('all records','As is',B),('no follow-up dated after 2024','Strict',O))):
    vals=[t[k][q][0] for _,q in gr]; xb=np.arange(4)+(j-.5)*.38; a2.bar(xb,vals,.36,color=c,label=n)
    for a,b_ in zip(xb,vals): a2.text(a,b_+.03,f'{b_:.2f}',ha='center',fontsize=5.6,rotation=90)
for i,f in enumerate(fl): a2.plot([i-.4,i+.4],[f,f],color='#222',lw=1,ls='--',label='Flag all' if i==0 else None)
a2.set_xticks(range(4)); a2.set_xticklabels([n for n,_ in gr],fontsize=5.3,rotation=90); a2.set_ylim(0,1.35); a2.set_yticks([0,.5,1]); a2.set_title('(b) Trained to 2024',fontsize=7.5); a2.legend(frameon=False,fontsize=5.8,loc='upper center',ncol=3,columnspacing=.6,handlelength=1); a2.tick_params(axis='x',length=0)
fig.savefig(P1+'p1_fixed_time.png'); plt.close(fig)
# ---- P1 alarms
A=[('TF-IDF,\nrandom',15.0,0.0),('TF-IDF,\nnew maker',4.0,2.0),('RoBERTa,\nnew maker',11.4,9.6),('Keyword\nrule',7.0,7.0),('Flag\nall',22,28)]; fig,ax=plt.subplots(figsize=(3.4,1.85)); xb=np.arange(len(A))
ax.bar(xb-.2,[a[1] for a in A],.38,color=B,label='Found: companies with a wrong-result report (of 22)'); ax.bar(xb+.2,[a[2] for a in A],.38,color=O,label='False alarms: companies without one (of 28)')
for i,a in enumerate(A): ax.text(i-.2,a[1]+.5,f'{a[1]:g}',ha='center',fontsize=6.5,color=B); ax.text(i+.2,a[2]+.5,f'{a[2]:g}',ha='center',fontsize=6.5,color=O)
ax.set_xticks(xb); ax.set_xticklabels([a[0] for a in A],fontsize=6.3); ax.set_ylim(0,31); ax.set_ylabel('Companies'); ax.legend(frameon=False,fontsize=6.2,loc='lower center',bbox_to_anchor=(.47,1.0)); ax.tick_params(axis='x',length=0); fig.savefig(P1+'p1_alarms.png'); plt.close(fig)
# ================= Paper 2
dev=pd.read_csv('data/devices.csv'); q=dev[~dev.is_supplement]; Lk=pd.read_csv('out/cisa_links_judged.csv'); Lk['rk']=(Lk.level=='in scope').astype(int); lv=Lk.sort_values('rk',ascending=False).drop_duplicates('submission').set_index('submission').level
top=q.sort_values('n_reports',ascending=False).head(6); nm=['Dario glucose meter (2015)','VITEK MS (2013)','Voluson SWIFT (2023)','Voluson S6 to S10 (2022)','HYDROS robotic system (2024)','Voluson P6, P8 (2022)']; col={'in scope':O,'family':'#e0a458'}; fig,ax=plt.subplots(figsize=(3.4,1.75))
for i,(r_,n) in enumerate(zip(top.itertuples(),nm)):
    c=col.get(lv.get(r_.submission),GR); ax.barh(5-i,r_.n_reports,.7,color=c); ax.text(r_.n_reports+8,5-i,str(r_.n_reports),va='center',fontsize=6.8); print(n,r_.device[:30],r_.decision_year,r_.n_reports,lv.get(r_.submission))
ax.set_yticks(range(6)); ax.set_yticklabels(nm[::-1],fontsize=6.6); ax.set_xlabel('MAUDE reports'); ax.set_xlim(0,640)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=O,label='CISA: within stated scope'),Patch(color='#e0a458',label='CISA: family named'),Patch(color=GR,label='Not named by CISA')],frameon=False,fontsize=6.2,loc='lower right'); ax.tick_params(axis='y',length=0); fig.savefig(P2+'p2_top_six.png'); plt.close(fig)
# audit hits
F=pd.read_csv('out/maude_nonmatch_audit_found.csv'); lab={'K262196':'Orthodontic planning system (2026)','K251639':'Spine navigation headset (2025)','K242551':'Cardiac image archive (2025)','K222428':'Cardiac image archive (2022)','K232500':'Handheld ultrasound (2023)','K261289':'Spine analysis software (2026)','K213504':'CT scanner (2022)','K251481':'General ultrasound system (2025)','K250650':'Cardiac CT scanner (2025)','DEN160044':'Hypotension prediction software (2018)'}
F=F.sort_values(['reports','after'],ascending=False).reset_index(drop=True); fig,ax=plt.subplots(figsize=(3.4,2.25)); yy=np.arange(len(F))[::-1]
ax.barh(yy,F.reports,.72,color='#c9d3e0',label='All reports with the same name and company'); ax.barh(yy,F.after.clip(lower=.0001),.72,color=B,label='Received after the FDA decision')
for i,r_ in zip(yy,F.itertuples()): ax.text(r_.reports*1.15,i,f'{r_.reports} / {r_.after}',va='center',fontsize=6.5)
ax.set_xscale('log'); ax.set_xlim(.8,6000); ax.set_yticks(yy); ax.set_yticklabels([lab[s] for s in F.submission],fontsize=6.3); ax.set_xlabel('Reports (log scale); labels: all / after decision'); ax.legend(frameon=False,fontsize=6,loc='lower center',bbox_to_anchor=(.3,1.0)); ax.tick_params(axis='y',length=0); fig.savefig(P2+'p2_audit_hits.png'); plt.close(fig); print(F[['submission','reports','after']].to_string())
# levels
lev=[('Vendor group\nhas an advisory',330,58,1512),('Product family\nnamed',86,22,1189),('Within stated\nscope',23,8,605),('Affected version\nconfirmed',0,0,0)]; fig,ax=plt.subplots(figsize=(3.4,1.8)); yy=np.arange(4)[::-1]
ax.barh(yy,[l[1] for l in lev],.7,color='#f0c9a4',label='Listed devices'); ax.barh(yy,[l[2] for l in lev],.7,color=O,label='of which with a MAUDE report')
for i,l in zip(yy,lev): ax.text(l[1]+6,i,f'{l[1]} devices, {l[2]} with a report\n({l[3]:,} reports)' if l[1] else '0 devices',va='center',fontsize=6.4)
ax.set_yticks(yy); ax.set_yticklabels([l[0] for l in lev],fontsize=6.6); ax.set_xlim(0,560); ax.set_xlabel('Listed devices'); ax.legend(frameon=False,fontsize=6.3,loc='lower right'); ax.tick_params(axis='y',length=0); fig.savefig(P2+'p2_levels.png'); plt.close(fig)
