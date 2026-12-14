"""Redundancy audit: quantify the cost of duplicate boxes under different matchers."""
import numpy as np
from cp45_panels import arr,read,iou,BUILD,DEST,evaluate,truth,dump


def dedup(rows,level,kind='hard'):
    a=arr(rows);mat=iou(a,a)*(a[:,0,None]==a[None,:,0]);out=[];live=np.ones(len(rows),bool)
    for j,b in enumerate(a):
        if not live[j]:continue
        conflict=mat[j]>level;conflict[:j+1]=False;conflict&=live
        if kind=='hard':live[conflict]=False
        elif kind=='decay':a[conflict,5]*=(1.-mat[j,conflict])**1.4
        elif kind=='relative':live[conflict&(a[:,5]<b[5]*.45)]=False
        elif kind=='same':
            # Distinct objects that overlap usually have different sizes/centres.
            dist=np.abs(a[:,1:3]-b[1:3])/np.minimum(a[:,3:5],b[3:5]).clip(1.e-6)
            live[conflict&(dist.max(1)<.12)]=False
        out.append(b.tolist())
    return sorted(out,key=lambda r:-r[-1])


def groups():
    return {tag:read(path) for tag,path in [('base',BUILD/'fold0/two400.json'),('tm',BUILD/'fold0/three53.json'),('strong',DEST/'strong-two400.json'),('strong53',DEST/'strong-three53.json')]}


def main():
    g=truth();rep={}
    for tag,p in groups().items():
        b=evaluate(p,g);docs=rep[tag]={}
        for kind,t in [('hard',.65),('hard',.5),('decay',.5),('relative',.52),('same',.50)]:
            q={n:dedup(rows,t,kind) for n,rows in p.items()};m=evaluate(q,g);delta=[m[k]-b[k] for k in ('primary','alternative','ap50','ap75','ap90')];counts=sum(len(p[n])-len(q[n]) for n in p)
            docs[f'{kind}-{t}']=dict(delta=delta,removed=counts,metrics=m);print(tag,kind,t,counts,np.round(delta,5),flush=True)
        dump(DEST/'duplicates.json',rep)

if __name__=='__main__':main()
