import csv,glob,re,os,statistics as st
R={}
for f in glob.glob('hpc/nt/nt_*.eval.csv'):
    m=re.match(r'nt_(walker|cheetah|quadruped)_([a-z0-9]+)_(.+)_s(\d+)@',os.path.basename(f)); rows=list(csv.DictReader(open(f)))
    if m and rows: R[m[1],m[2],m[3],int(m[4])]=[{k[:-5]:float(v) for k,v in r.items() if k.endswith('_mean')} for r in rows]
avg=lambda ds:{t:st.mean(d[t] for d in ds) for t in ds[0]}
E={k:avg(r[1:][-5:]) for k,r in R.items()}
L=lambda x:'/'.join('%.0f'%v for v in x)
for env in('cheetah','quadruped'):
    Z={s:avg([r[0] for (e,v,q,s2),r in R.items() if e==env and s2==s and '-' not in q and 'wf' not in v]) for s in(1,2,3)}
    print('##',env,'n evals',{len(r) for k,r in R.items() if k[0]==env})
    for v in('f25wfr','f25'):
        seqs=sorted({k[2] for k in E if k[0]==env and k[1]==v},key=lambda q:(q.count('-'),q)); acc={0:[],1:[]}
        for q in seqs:
            p=q.split('-'); r=[E[env,v,q,s] for s in(1,2,3)]; out=f'{v:7}{q:15}'
            for t in p:
                z=[Z[s][t] for s in Z]; x=[a[t] for a in r]; out+=f' {t}: z {st.mean(z):.0f} ({L(z)}) -> {st.mean(x):.0f}+-{st.stdev(x):.0f} ({L(x)});'
            if len(p)==2:
                o=[E[env,v,p[0],s][p[0]] for s in(1,2,3)]; x=[a[p[0]] for a in r]; out+=f' KEPT {100*(st.mean(x)/st.mean(o)-1):+.0f}% (own {st.mean(o):.0f}; {L([100*(b/c-1) for b,c in zip(x,o)])})'
            oth=[t for t in r[0] if t not in p]; g=lambda d:st.mean(d[t] for t in oth)
            c=[100*(g(a)/g(Z[s])-1) for s,a in zip((1,2,3),r)]; al=100*(st.mean(st.mean(a.values()) for a in r)/st.mean(st.mean(Z[s].values()) for s in Z)-1)
            oc=100*(st.mean(map(g,r))/st.mean(g(Z[s]) for s in Z)-1)
            print(out,f' others {oc:+.1f}% ({L(c)}) all {al:+.1f}%'); acc[q.count('-')].append(oc)
        print('   mean others single %.1f seq %.1f'%tuple(st.mean(acc[i]) for i in(0,1)))
