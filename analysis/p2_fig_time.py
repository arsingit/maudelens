import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'figure.dpi':300,'savefig.bbox':'tight'})
dev=pd.read_csv('data/devices.csv',parse_dates=['decision_date']); rep=pd.read_csv('data/reports.csv',dtype=str); q=dev[~dev.is_supplement].copy(); q['fu']=(pd.Timestamp('2026-12-09')-q.decision_date).dt.days
rep['dt']=pd.to_datetime(rep.date_received); m=rep.merge(q[['submission','decision_date']],on='submission'); m['lag']=(m.dt-m.decision_date).dt.days; q['lag']=q.submission.map(m[m.lag>=0].groupby('submission').lag.min())
fig,ax=plt.subplots(figsize=(3.4,2.5))
for i,(n,mk,c,ls) in enumerate((('before 2022',q.decision_year<2022,'#4A5568','-'),('2022 to 2023',q.decision_year.isin([2022,2023]),'#1E7B8C','-'),('2024 to 2026',q.decision_year>=2024,'#C8651B','--'))):
    s=q[mk]; t=np.where(s.lag.notna(),s.lag,s.fu); ev=s.lag.notna().values; X=[0];Y=[0];Q=1
    end=1460 if (t>=1460).sum()>=100 else max(u for u in range(0,1461) if (t>=u).sum()>=100)
    for u in sorted(set(t[ev])):
        if u>end: break
        Q*=1-((t==u)&ev).sum()/(t>=u).sum(); X.append(u/365);Y.append(100*(1-Q))
    X.append(end/365);Y.append(Y[-1]); ax.step(X,Y,where='post',color=c,ls=ls,lw=1.7,label=n)
    nr=[int((t>=d).sum()) for d in(0,365,730,1095,1460)]; print(n,end,nr,round(Y[-1],1))
    for x,k in enumerate(nr):
        ax.text(x,-4.1-i*.95,str(k) if k else '-',color=c,fontsize=6.5,ha='center')
ax.text(-.62,-3.2,'Devices under observation',fontsize=6.5,color='#333')
ax.set_xlabel('Years since FDA decision',labelpad=1); ax.set_ylabel('Devices with a first report (%)'); ax.set_xlim(0,4); ax.set_ylim(0,11); ax.set_xticks(range(5)); ax.yaxis.grid(True,color='#e3e3e3',lw=.5); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=7,loc='upper left',title='Year of decision',title_fontsize=7)
fig.savefig('out/p2_time_to_first_report.png')
