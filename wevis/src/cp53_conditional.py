"""Ablate signed errors conditioned on *proposal* size, with cross-fit scene isolation."""
from cp53_bias import read,arr,truth,BUILD,WV,iou,corners,dump,np
from cp25_geometry import center
from pool_metrics import map_on
from cp45_panels import DEST

META=read(WV/'fold0/images.json')

def gather(p,g):
    residuals=[]
    for n in sorted(p):
        b=arr(p[n]);t=g[n];size=np.array([META[n]['width'],META[n]['height']]);m=iou(b,t)*(b[:,None,0]==t[None,:,0]);used=set()
        for a,ov in zip(b,m):
            if not len(ov) or ov.max()<.5 or ov.argmax() in used:continue
            j=ov.argmax();used.add(j);wh=a[3:5]*size
            d=(corners(t[j:j+1,1:5])-corners(a[None,1:5]))[0]*np.tile(size,2)
            residuals.append([META[n]['inner_fold'],*wh,*d])
    return np.asarray(residuals)

def estimate(data):
    # Translation and log-scale are independent; shrink the correction toward zero.
    wh=data[:,1:3];err=data[:,3:];models=[]
    for k in [0,1]:
        scale=wh[:,k];mid=.5*(err[:,k]+err[:,k+2]);span=err[:,k+2]-err[:,k]
        grid=np.arange(2,9.01,.25);values=[]
        for x in grid:
            z=np.abs(np.log2(scale)-x)<.58;w=z.sum()/(z.sum()+95.)
            if z.any():values.append([np.median(mid[z])*w,np.median(span[z])*w])
            else:values.append([0.,0.])
        models.append([grid.tolist(),np.asarray(values).T.tolist()])
    return models

def apply(rows,sz,model):
    b=arr(rows);d=np.tile(sz,2);e=corners(b[:,1:5])*d
    for k,(grid,(pos,span)) in enumerate(model):
        x=np.log2(b[:,3+k]*sz[k]);w=np.clip((7.-x)/1.5,0,1)
        shift=np.interp(x,grid,pos)*w;grow=np.interp(x,grid,span)*w
        e[:,k]+=shift-grow*.5;e[:,k+2]+=shift+grow*.5
    q=center((e/d).clip(0,1));z=(q[:,2:]>.0005).all(1);b[z,1:5]=q[z]
    return b.tolist()

def run():
    gt=truth();base=read(BUILD/'fold0/two400.json');res=gather(base,gt);out={}
    for k in [0,1]:
        for low in [0,12,20,32,48,96,160]:
            hi={0:12,12:20,20:32,32:48,48:96,96:160,160:2000}[low];q=res[(res[:,k+1]>=low)&(res[:,k+1]<hi)]
            if len(q):print('dimension',k,low,len(q),'median target adjustment',np.round(np.median(q[:,[3+k,5+k]],0),3),'length',round(np.median(q[:,5+k]-q[:,3+k]),3))
    for key,path in [('orig',BUILD/'fold0/two400.json'),('three',BUILD/'fold0/three53.json'),('strong',DEST/'strong-two400.json'),('strong53',DEST/'strong-three53.json')]:
        p=read(path);models=[estimate(res[res[:,0]!=f]) for f in range(5)]
        q={n:apply(rows,[META[n]['width'],META[n]['height']],models[META[n]['inner_fold']]) for n,rows in p.items()}
        a,b=[map_on(v,gt,sorted(p)) for v in [p,q]];diff=[b[u]-a[u] for u in ['map50_95','map50','map75']];print(key,np.round(diff,6));out[key]=dict(before=a,after=b,delta=diff)
    dump(BUILD/'cp53/proposal.json',out)
if __name__=='__main__':run()
