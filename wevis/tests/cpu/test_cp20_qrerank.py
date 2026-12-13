import numpy as np
from cp20_qrerank import Data, COMMON, CROSS, MODELS, fit
from pool_metrics import map_on


def test_order_changes_tp_but_not_candidates():
    data=Data.__new__(Data)
    data.names=['i']
    data.p={'i':[[0,.5,.5,.2,.2,.8],[0,.51,.5,.2,.2,.6]]}
    data.slices={'i':slice(0,2)}
    data.s=np.array([.8,.6])
    data.x=np.log(data.s[:,None]+1e-6)
    truth={'i':np.array([[0,.5,.5,.2,.2]])}
    from metrics import _match
    rows=np.array(data.p['i'])
    data.events=[('i',0,np.arange(2),rows,truth['i'],_match(rows,truth['i']))]
    assert data.rows(data.score(None,0))==data.p
    s=data.score(np.array([-.5,.5]),1)
    assert data.rows(s)['i'][0][:5]==data.p['i'][1][:5]
    assert data.evaluator({'i'})(s)==map_on(data.rows(s),truth,['i'])['map50_95']


def test_no_target_or_scaling_leakage():
    rng=np.random.default_rng(23)
    data=Data.__new__(Data)
    data.cols=COMMON+CROSS
    assert 'class_id' not in data.cols
    data.x=rng.normal(size=(250,len(data.cols)))
    data.y=rng.random(250)
    train=np.arange(250)<200
    for m,grid in MODELS.items():
        before=fit(data,train,data,~train,m,grid[0])[0]
        data.y[~train]+=100
        data.x[-1]+=100
        after=fit(data,train,data,~train,m,grid[0])[0]
        np.testing.assert_array_equal(before[:-1],after[:-1])
