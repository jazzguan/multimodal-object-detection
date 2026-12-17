"""Measure native-pixel border evidence on existing ensembles, without using scores as labels."""
from cp70 import RUN,BASE,CACHE,Net,torch,np,strips,SIGN,R
from cp45_panels import truth,read,evaluate,DEST
from cp22_data import dump
from cp55_route import transfer


@torch.no_grad()
def measure(model,image,rows):
    if not rows:
        return np.empty((0,4,2*R+1))
    x,_,_=strips(image,rows)
    y=torch.from_numpy(x).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=(model(y).float()+model(y.flip(1)).float())*.5
    return pred.cpu().numpy().reshape(len(rows),4,-1)


def correct(rows,size,logits,sigma=1.,amount=.6):
    if not rows:
        return []
    a=np.array(rows,float)
    lo=a[:,1:3]-a[:,3:5]*.5
    hi=a[:,1:3]+a[:,3:5]*.5
    dims=np.tile(size,2)
    u=np.c_[lo,hi]*dims
    width=np.tile(a[:,3:5],2)*dims
    pixel=np.rint(u)[:,:,None]+np.arange(-R,R+1)*SIGN[:,None]
    shift=pixel-u[:,:,None]
    sd=(.9+.033*width).clip(1.,5.)*sigma
    energy=.78*logits-.5*(shift/sd[:,:,None])**2
    p=np.exp(energy-energy.max(2,keepdims=True))
    edge=(p*shift).sum(2)/p.sum(2)
    cap=np.minimum(.09*width,6)
    z=((u+np.clip(amount*edge,-cap,cap))/dims).clip(0,1)
    ok=(z[:,2:]>z[:,:2]).all(1)
    a[ok,1:3]=.5*(z[ok,:2]+z[ok,2:])
    a[ok,3:5]=z[ok,2:]-z[ok,:2]
    return a.tolist()


def run(epoch=14):
    gt=truth()
    torch.set_num_threads(2)
    model=Net().cuda().eval()
    model.load_state_dict(torch.load(RUN/f'e{epoch}.pt',map_location='cuda',weights_only=True))
    banks={}
    for tag in ['two400','three53']:
        p=read(BASE/f'fold0/{tag}.json')
        banks[tag]=p
        banks['cp55-'+tag]=transfer(p,read(DEST/f'cp37-{tag}.json'))
    bank={tag:{} for tag in banks}
    sizes={}
    for i,n in enumerate(sorted(gt)):
        im=np.load(CACHE/(n+'.npy'),mmap_mode='r')
        sizes[n]=im.shape[1::-1]
        for tag,p in banks.items():
            if n in p:
                bank[tag][n]=measure(model,im,p[n])
        if i%100==99:
            print('images',i+1)
    report={}
    for tag,p in banks.items():
        ref=evaluate(p,gt)
        report[tag]={'base':ref}
        for sigma,amount in [(1.,.6),(.65,.6),(1.,1.)]:
            q={n:correct(v,sizes[n],bank[tag][n],sigma,amount) for n,v in p.items()}
            m=evaluate(q,gt)
            key=f'{sigma}-{amount}'
            report[tag][key]=m
            print(tag,key,round(m['primary'],6),*[round(m[k]-ref[k],5) for k in ('primary','alternative','ap50','ap75','ap90')])
            dump(RUN/f'{tag}-e{epoch}-{key}.json',q)
        dump(RUN/f'scores-e{epoch}.json',report)


if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 14)
