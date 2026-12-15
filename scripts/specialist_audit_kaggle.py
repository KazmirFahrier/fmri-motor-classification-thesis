"""Audit frozen outputs. No prediction fitting or rule selection here."""
frozen_out=outputs["count_check"]
# Independent reconstruction by deleting each position and checking quotas.
alt=pred.copy()
all_positions=pred.copy()
wrong_peer=np.empty(len(y),int)
wrong_peer[idx]=idx[:,np.arange(7,-1,-1)^1]
count_only=pred.copy()
for seed in range(5):
    for row in idx:
        j=int(np.argmin(confidence[seed,row[::-1]]))
        target=row[7-j]
        for e in row:
            need=2-np.bincount(pred[seed,row[row!=e]],minlength=4)
            if sorted(need.tolist())!=[0,0,0,1]:
                continue
            label=int(need.argmax())
            if e==target:
                count_only[seed,e]=label
            if pred[seed,row[7-int(np.flatnonzero(row==e)[0])]]==label:
                all_positions[seed,e]=label
                if e==target:
                    alt[seed,e]=label
assert np.array_equal(alt,frozen_out)
sham=np.where(route&(pred[:,wrong_peer]==missing),missing,pred)
assert np.array_equal(y[wrong_peer],y^2)
controls=dict(D5=pred,frozen=frozen_out,count_only=count_only,
              mirror_only=outputs["mirror"],wrong_pair=sham)
assert (frozen_out==y).sum()==13496
loss=ok&(frozen_out!=y)
gain=~ok&(frozen_out==y)
assert loss.sum()==3 and gain.sum()==268
assert (peer[loss]!=np.broadcast_to(y,shape)[loss]).all()
# A lost decision requires errors beyond its mirror: the wrong mirror alone
# would create a deficit in the true class, not the proposed replacement.
def describe(mask):
    rows=[]
    for seed,r in zip(*np.where(mask[:,idx].any(2))):
        row=idx[r]
        e,=row[mask[seed,row]]
        m=mirror[e]
        other=row[(row!=e)&(row!=m)]
        rows.append(dict(other_errors=int((~ok[seed,other]).sum()),
                         mirror_wrong=int(not ok[seed,m]),
                         arm_swap=int(pred[seed,e]>=2 and peer[seed,e]>=2),
                         personal_supports_original=int(own[seed,e]==pred[seed,e]),
                         original_votes_correct=int(ok[:,e].sum()),
                         mirror_votes_correct=int(ok[:,m].sum()),
                         same_event_losses=int(loss[:,e].sum())))
    events=np.flatnonzero(mask.any(0))
    return dict(unique_events=len(events),participants=int(len(np.unique(people[events]))),
                hist={key:np.bincount([item[key] for item in rows]).tolist() for key in rows[0]})

report["loss"]=describe(loss)
report["gain"]=describe(gain)
report["controls"]={}
def by_person(values):
    return values[:,idx].reshape(5,62,48).mean((0,2))

with threadpool_limits(limits=2):
    for name,out in controls.items():
        stats=summarize(out,y>=0)
        stats["frozen_minus_control_ci"]=np.quantile(
            weights@by_person((frozen_out==y).astype(float)-(out==y))/62,[.025,.975]).tolist()
        report["controls"][name]=stats
    # Linear expectation for one uniformly selected position per run.
    expected=ok+((all_positions==y).astype(float)-ok)/8
    report["random_route"]=dict(accuracy=float(expected.mean()),
        expected_fixed=float(((all_positions==y)&~ok).sum()/8),
        expected_lost=float(((all_positions!=y)&ok).sum()/8),
        frozen_minus_control_ci=np.quantile(
            weights@by_person((frozen_out==y)-expected)/62,[.025,.975]).tolist())
print(json.dumps(report),flush=True)
save("complete")
(work/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
