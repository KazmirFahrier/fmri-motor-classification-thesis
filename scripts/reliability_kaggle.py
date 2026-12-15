"""Appended to frozen specialist. Each score estimates correctness of one event."""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss

assert np.isfinite(quality).all()
special=outputs["count_check"]
changed=special!=pred
lost=changed&ok
fixed=changed&(special==y)
assert (changed.sum(),lost.sum(),fixed.sum())==(273,3,268)
# Features at the event to be trusted, not the event to be overwritten.
def support(scores,classes):
    chosen=np.take_along_axis(scores,classes[...,None],axis=2)[...,0]
    rival=np.where(classes[...,None]==np.arange(4),-np.inf,scores).max(2)
    return chosen-rival

imaging=np.dstack((quality,support(personal_scores,pred)))
context=np.dstack((confidence,confidence[:,mirror],pred==peer,
                   support(personal_scores[:,mirror],pred)))
models=dict(margin=confidence[...,None],imaging=imaging,
            combined=np.concatenate((context,imaging),axis=2))
probs={key:np.full(shape,np.nan) for key in models}

with threadpool_limits(limits=2):
    for i,sp in enumerate(splits):
        s=i//6
        va=sp["val_idx"]
        for person in np.unique(people[va]):
            fit=va[people[va]!=person]
            test=va[people[va]==person]
            assert len(test)==48 and not np.isin(person,people[sp["train_idx"]])
            assert not np.isin(people[fit],people[sp["train_idx"]]).any()
            for name,features in models.items():
                model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
                model.fit(features[s,fit],ok[s,fit])
                assert np.isnan(probs[name][s,test]).all()
                probs[name][s,test]=model.predict_proba(features[s,test])[:,1]

def association(mask):
    a=(~ok)[mask]
    b=(~ok[:,mirror])[mask]
    return dict(n=len(a),both_wrong=int((a&b).sum()),
                phi=float(np.corrcoef(a,b)[0,1]),
                mirror_error_given_error=float(b[a].mean()),
                mirror_error_given_correct=float(b[~a].mean()))

once=np.zeros_like(ok)
once[:,idx[:,:4]]=True
report["association"]=dict(first_to_second=association(once),routed=association(route),
                           routed_arm=association(route&(y>=2)))
report["reliability"]={}
report["gates"]={}
with threadpool_limits(limits=2):
    for name,p in probs.items():
        assert np.isfinite(p).all()
        pm=p[:,mirror]
        def evaluate(mask):
            truth=ok[:,mirror][mask]
            return dict(n=len(truth),wrong=int((~truth).sum()),
                        auc=float(roc_auc_score(truth,pm[mask])),
                        brier=float(brier_score_loss(truth,pm[mask])),
                        average_probability=float(pm[mask].mean()),observed=float(truth.mean()))
        report["reliability"][name]=dict(routed=evaluate(route),proposals=evaluate(changed))
        for cutoff in (.5,.8):
            reject=pm<cutoff
            out=np.where(reject,pred,special)
            assert np.array_equal(out[~changed],pred[~changed])
            change=((out==y).astype(float)-(special==y))[:,idx].reshape(5,62,48).mean((0,2))
            report["gates"][name+str(cutoff)]=dict(
                protected=int((reject&lost).sum()),blocked_fixes=int((reject&fixed).sum()),
                blocked_other=int((reject&changed&~lost&~fixed).sum()),
                versus_specialist_ci=np.quantile(weights@change/62,[.025,.975]).tolist(),
                overall=summarize(out,y>=0),arms=summarize(out,y>=2),
                upper=summarize(out,y==3),last=summarize(out,runs==6))
    report["reference"]=summarize(special,y>=0)
save("complete")
(work/"reliability.json").write_text(json.dumps(report,indent=2,allow_nan=False))
