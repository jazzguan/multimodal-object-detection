"""Compare label coordinate precision; never tune with test images."""
from cp24_rank import *


def pixel(p,sizes,mode):
    snapped=snap(p,sizes)
    result={}
    for n,rows in p.items():
        a=np.array(rows,float).reshape(-1,6);b=np.array(snapped[n],float).reshape(-1,6)
        dims=a[:,3:5]*np.array(sizes[n]);area=dims.prod(1)
        if mode=='big':mask=(area>1024)[:,None]
        if mode=='axis':mask=np.tile(dims>32,(1,2))
        if mode=='soft':mask=np.clip((area**.5-16)/32,0.,1.)[:,None]
        if mode=='near':mask=(np.abs((corners(a[:,1:5])-corners(b[:,1:5]))*np.tile(sizes[n],2))<.25)
        change=(corners(b[:,1:5])-corners(a[:,1:5]))*mask
        c=center(corners(a[:,1:5])+change)
        ok=(c[:,2:]>0).all(1);a[ok,1:5]=c[ok];result[n]=a.tolist()
    return result

if __name__=='__main__':
    ctx=context(); result={}
    for tag in ('two400','three53'):
        p=read_predictions(BUILD/'fold0'/(tag+'.json'));base=reference(p,tag,ctx)
        result[tag]={}
        for mode in ['big','axis','soft','near']:
            stats=measure(pixel(p,ctx[1],mode),ctx)
            d=delta_metrics(stats,base);result[tag][mode]=dict(stats=stats,delta=d)
            print(tag,mode,'delta',*(f'{d[k]:+.6f}' for k in ['map50_95','map75','small_ap75','noTri','gt_weighted']),flush=True)
    dump(BUILD/'cp24-pixel.json',result)
