"""Paper 2, Fig. 2: linked MAUDE reports by year received and type of event."""
import pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r=pd.read_csv('data/reports.csv',dtype=str); r['y']=r.year.astype(int); r=r[r.y>=2014]; r['k']=r.event_type.where(r.event_type.eq('Malfunction'),'Injury or death').where(r.event_type.isin(['Malfunction','Injury','Death']))
t=r.groupby(['y','k']).size().unstack(fill_value=0).reindex(range(2014,2027),fill_value=0)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':300,'savefig.bbox':'tight'}); fig,ax=plt.subplots(figsize=(3.4,2.2))
ax.bar(t.index,t['Malfunction'],color='#2f6fc4',label='Malfunction'); ax.bar(t.index,t['Injury or death'],bottom=t['Malfunction'],color='#c8651b',label='Injury or death')
ax.set_xticks(t.index); ax.set_xticklabels([str(y)[2:] for y in t.index]); ax.set_xlabel('Year report received (20xx)'); ax.set_ylabel('Reports'); ax.legend(frameon=False,fontsize=7); fig.savefig('out/p2_reports_by_year.png')
