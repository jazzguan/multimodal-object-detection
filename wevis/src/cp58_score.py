"""Model coverage and localization separately, using ensemble disagreement on real proposals."""
from cp57_edges import np,associates,iou
from metrics import _match


def design(rows,sources,edge,size,t=None):
    a=np.asarray(rows,float).reshape(-1,6);n=len(a)
    c,x,y,w,h,s=a.T;area=w*h;px=np.sqrt(area*np.prod(size))
    m=iou(a,a);np.fill_diagonal(m,0);same=c[:,None]==c[None,:];prev=np.tri(n,k=-1,dtype=bool)
    filt=np.log(s.clip(1e-7));logpx=np.log(px.clip(1))
    density=same@np.minimum(1,s/.25);above=(same*prev)@np.minimum(1,s/.25)
    margin=np.minimum.reduce([x-w/2,1-x-w/2,y-h/2,1-y-h/2]);e=np.asarray(edge).reshape(n,9)
    X=[s,np.sqrt(s),filt,np.log1p(-s.clip(0,.999)),logpx,np.log(area),np.abs(np.log(w/h)),np.log(w/h),
       logpx.clip(2.5,4.2),x,y,np.abs(y-.5),np.clip(margin,0,.04),np.log1p(density),np.log1p(above),
       e[:,8],np.log(e[:,4:8].mean(1).clip(.001)),np.abs(e[:,:4]).mean(1),np.abs(e[:,:4]).max(1)]
    for cond in [same&prev,same&~prev,~same]:
        om=m*cond;X.extend([om.max(1), (om*s).max(1), (om>.42).sum(1).clip(0,2)])
    agreement=[]
    for src in sources:
        d,prob,q,_=associates(a,src);rel=np.log(.02+prob)
        X.extend([prob,rel,q,q*prob,np.abs(d).mean(1),np.abs(d).max(1),np.sqrt(prob)*q**2,(prob>0)*1.])
        agreement.append(prob*q)
    strength=np.stack(agreement,1);X.extend([strength.max(1),strength.mean(1),strength.std(1)])
    X=np.stack(X,1);assert np.isfinite(X).all()
    if t is None:return X
    hit=np.zeros((n,10))
    for k in np.unique(c):hit[c==k]=_match(a[c==k],t[t[:,0]==k])
    return X,hit


def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-25,25)))


def train(x,h):
    mu=x.mean(0);std=x.std(0).clip(.0001);u=((x-mu)/std).clip(-4,4);w=np.zeros((len(mu)+1,2))
    z=np.c_[np.ones(len(u)),u];weight=h[:,0];target=h.mean(1)
    for j,(y,b) in enumerate([(weight,np.ones(len(u))),(target,weight)]):
        a=np.diag([1]+[40]*len(mu));beta=w[:,j]
        for _ in range(12):
            p=sigmoid(z@beta);grad=z.T@(b*(p-y))+a@beta;hess=(z.T*(b*p*(1-p)))@z+a
            beta-=np.linalg.solve(hess,grad)
    return mu,std,w


def predict(x,model):
    mu,std,w=model;z=np.c_[np.ones(len(x)),((x-mu)/std).clip(-4,4)];return sigmoid(z@w)


def combine(rows,probs,amount=.55):
    a=np.array(rows,float).reshape(-1,6);p=probs.prod(1)
    a[:,5]=np.exp((1-amount)*np.log(a[:,5].clip(1e-8))+amount*np.log(p.clip(1e-8)))
    return sorted(a.tolist(),key=lambda v:-v[-1])
