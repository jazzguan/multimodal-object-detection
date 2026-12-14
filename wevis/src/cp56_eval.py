"""Estimate incremental information from native sensor contrast on matched controls."""
from cp24_rank import np,collect,context,update,BUILD,sha,dump,FOLD
from cp45_panels import read,truth,DEST
from cp56_stripes import D
from pool_metrics import map_on
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import time


def run():
    g,sizes,scene,bins=context();t=time.time();v=read(FOLD/'vlm_cp21b_cp9_val400.json');det=read(FOLD/'cp18a_val400_xc.json');data={}
    paths={'two':BUILD/'fold0/two400.json','three':BUILD/'fold0/three53.json','strong':DEST/'strong-two400.json','strong53':DEST/'strong-three53.json'}
    for k,path in paths.items():
        b=read(path);raw=np.load(D/(k+'.npz'));assert str(raw['source'])==sha(path)
        d=collect(b,sizes,v,det,gt=g);s=raw['x'];assert len(s)==len(d['y'])
        x=d['X'];order=np.repeat(raw['names'],raw['counts']);assert list(d['names'])==list(order)
        data[k]=dict(b=b,names=order,x=x,z=s,y=d['y'])
    h=data['two'];pred={};summary={}
    for title,add in [('support',False),('sensor',True)]:
        def design(d):
            if not add:return d['x']
            # Four channels per repeated statistic plus twelve joint features per aggregation.
            a=d['z'].reshape(len(d['x']),6,120)
            return np.column_stack([d['x'],a[:,[0,2,3],:].reshape(len(a),-1)])
        x=design(h);q={k:np.full(len(d['y']),np.nan) for k,d in data.items()}
        for j,held in enumerate(bins):
            exclude={scene[n] for n in held};included=np.array([scene[n] not in exclude for n in h['names']]);w=.18+np.sqrt(h['x'][included,0].clip(.0,1))
            m=HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=7,learning_rate=.07,early_stopping=False,min_samples_leaf=40,l2_regularization=2.,random_state=560+j)
            m.fit(x[included],h['y'][included],sample_weight=w)
            for k,d in data.items():
                sel=np.isin(d['names'],held)
                if sel.any():q[k][sel]=m.predict(design(d)[sel]).clip(0,1)
            print(title,j,round(time.time()-t,1),flush=True)
        pred[title]=q
    for k,d in data.items():
        p=d['b'];base=map_on(p,g,sorted(p));summary[k]={'base':base}
        for method in ['support','sensor','net_sensor']:
            x=pred['support'][k];z=pred['sensor'][k];assert np.isfinite(x+z).all()
            if method=='net_sensor':
                v=d['x'][:,0]*np.exp((z-x).clip(-.2,.2)/(x+.18));output=update(p,v,1.)
            else:output=update(p,pred[method][k],.65)
            result=map_on(output,g,sorted(p));summary[k][method]=result
            delta=np.array([result[u]-base[u] for u in ['map50_95','map50','map75']]);cls={i:round((a['ap']-base['per_class'][i]['ap'])*1000,1) for i,a in result['per_class'].items()}
            print(k,method,np.round(delta,6),cls,flush=True)
        dump(D/'report.json',summary)
if __name__=='__main__':
    with threadpool_limits(limits=3):run()
