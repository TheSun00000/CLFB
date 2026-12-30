"""Our B vs the pretrained B (control), new task alone, same stage-2 flags: f25wfr vs f25wfrpre. Reads hpc/nt (tools/seq_report_tdj.py fetches it)."""
import os,statistics as st
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'seq_aggregate_tdj.py')).read(); exec(s[:s.index("for env in(")])
S=(1,2,3); L=lambda x:'/'.join('%.0f'%v for v in x)
for env,T in (('walker',['run','one_leg_balance','crawl','kick_l']),('cheetah',['vel10','kick_b','jump','crawl']),('quadruped',['high','up_vel','walk','side_l'])):
    Z={s:avg([r[0] for (e,v,q,s2),r in R.items() if e==env and s2==s and '-' not in q and 'wf' not in v]) for s in S}
    D={};O=[];al={'z':[],'p':[],'o':[]}
    for t in T:
        z=[Z[s][t] for s in S]; p=[E[env,'f25wfrpre',t,s][t] for s in S]; o=[E[env,'f25wfr',t,s][t] for s in S]
        al['z']+=z; al['p']+=p; al['o']+=o; D[t]=[a-b for a,b in zip(o,p)]
        g=lambda d:st.mean(v for k,v in d.items() if k!=t)
        O+=[(g(Z[s]),g(E[env,'f25wfrpre',t,s]),g(E[env,'f25wfr',t,s])) for s in S]
        print(f'{env:9} {t:16} zero-shot {st.mean(z):4.0f} | pretrained B {st.mean(p):4.0f} ({L(p)}) | ours {st.mean(o):4.0f} ({L(o)}) | diff {st.mean(D[t]):+.0f} ({L(D[t])})')
    d=sum(D.values(),[]); sd=[st.mean(D[t][i] for t in T) for i in range(3)]
    print(f'== {env}: zs/pre/ours {L(st.mean(al[k]) for k in "zpo")}; diff {st.mean(d):+.0f}, wins {sum(x>0 for x in d)}/12, per seed {L(sd)}, without largest pair {(sum(d)-max(d))/11:+.0f}; others zs/pre/ours {L(st.mean(c) for c in zip(*O))}')
