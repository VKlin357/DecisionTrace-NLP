"""Fit masked character LR. Select fallback on development data only."""
import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common import rows,save,bridge,scores,counts


def fit():
    train=rows('train')
    masks=bridge(train,action='mask')
    tags=[act for r in train for act in r['acts']]
    vec=TfidfVectorizer(analyzer='char',ngram_range=(2,5),lowercase=False)
    X=vec.fit_transform([' '+s+' ' for dialog in masks for s in dialog])
    clf=LogisticRegression(C=1.,max_iter=500,tol=1e-6).fit(X,tags)
    model=dict(classes=clf.classes_.tolist(),bias=clf.intercept_.tolist(),
               v={key:[round(vec.idf_[j],9),*clf.coef_[:,j].round(9).tolist()]
                  for j,key in enumerate(vec.get_feature_names_out())})
    js=[r for group in bridge(train,action='verify',model=model) for r in group]
    diff=max(abs(v['p']-p) for v,p in zip(js,clf.predict_proba(X).max(axis=1)))
    assert diff<1e-6 and [v['act'] for v in js]==clf.predict(X).tolist()
    dev=rows('dev')
    grid=[]
    for t in (0.,.4,.5,.6,.7,.8,.9,.95,1.):
        pred=bridge(dev,model=model,method='hybrid',threshold=t)
        grid.append(dict(threshold=t,**counts(scores(dev,pred))))
    best=max(grid,key=lambda r:(r['joint'],r['focus'],r['evidence']))
    model['threshold']=best['threshold']
    save('results/dev.json',dict(grid=grid,chosen=best,export_max_error=float(diff),features=X.shape[1]))
    Path('web/model.json').write_text(json.dumps(model,ensure_ascii=False,separators=(',',':'))+'\n')
    print('dev',best)


if __name__=='__main__':
    fit()
