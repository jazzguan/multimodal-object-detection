from cp24_rank import *

def paired(base,p,ctx):
    draws=lambda x:np.array(bootstrap(x,ctx[0],ctx[2],return_draws=True))
    d=draws(p)-draws(base)
    return dict(ci95=np.percentile(d,[2.5,97.5]).tolist(),positive=float((d>0).mean()),n=len(d))

if __name__=='__main__':
    ctx=context();out={}
    for tag in ('two400','three53'):
        p=read_predictions(BUILD/'fold0'/(tag+'.json'))
        q=read_predictions(BUILD/'cp24-rank'/('all-65-'+tag+'.json'))
        out[tag]=paired(p,q,ctx)
        print(tag,out[tag],flush=True)
        dump(BUILD/'cp24-rank/interval.json',out)
