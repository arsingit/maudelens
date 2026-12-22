import json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r=json.load(open('out/codes_results.json')); t=json.load(open('out/trf_ci.json')); S=['random','device','vendor']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'figure.dpi':300,'savefig.bbox':'tight'})
fig,ax=plt.subplots(figsize=(3.4,2.6))
for j,(q,n,c,k) in enumerate((([r['ci_lr'][s] for s in S],'TF-IDF, logistic regression','#2f6fc4','o'),([r['ci_vec'][s] for s in S],'Word vectors','#c8651b','s'),([t['frozen '+s] for s in S],'RoBERTa, frozen','#3d8b4f','^'))):
    x=[i+(-.27,0,.27)[j] for i in range(3)]
    ax.errorbar(x,[a[0] for a in q],yerr=[[a[0]-a[1] for a in q],[a[2]-a[0] for a in q]],color=c,marker=k,ms=5.5,ls='none',elinewidth=1.1,capsize=3,label=n)
    for a,b in zip(x,q): ax.text(a,b[2]+.012,f'{b[0]:.2f}',color=c,fontsize=7,ha='center',va='bottom')
f=r['flag_all']['cap']['f1']; ax.axhline(f,color='#444',ls='--',lw=.9,zorder=0); ax.text(-.45,f-.055,f'flag every report {f:.2f}',fontsize=6.8,color='#444')
for b in(.5,1.5): ax.axvline(b,color='#ddd',lw=.6,zorder=0)
ax.set_xticks(range(3)); ax.set_xticklabels(['Random\nfolds','New\ndevice','New\nmanufacturer']); ax.set_xlim(-.5,2.5); ax.set_ylim(0,1.06); ax.set_ylabel('F1, wrong-result code'); ax.tick_params(axis='x',length=0)
ax.legend(frameon=False,fontsize=6.6,loc='lower center',bbox_to_anchor=(.46,1.0),ncol=3,columnspacing=.9,handletextpad=.2)
fig.savefig('out/p1_f1_by_split.png')
