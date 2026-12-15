"""Package paired preprocessing controls on top of frozen D5."""
import json
from pathlib import Path

scripts=Path(__file__).resolve().parent
root=scripts.parent/"findings_2026-08-18_interpretation/kaggle"
src=root/"confidence"
dest=root/"preprocess_pairs"
dest.mkdir(exist_ok=True)
meta=json.loads((src/"kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-preprocess-pairs",
            title="Thesis Arm Preprocess Pairs",code_file="pairs.py")
code=(src/"confidence.py").read_text().split("def summarize(accept,mask):")[0]
setup,analysis=(scripts/"preprocess_pairs_kaggle.py").read_text().split("# ANALYSIS")
def replace(a,b):
    global code
    assert code.count(a)==1,a
    code=code.replace(a,b)

replace("def corrected(z,t,vcal):",setup+"\ndef corrected(z,t,vcal):")
replace('                    seq=preprocess_sequence(data[key].astype("f"),recs)',
        '''                    seq=data[key].astype("f")
                    raw[start:start+len(recs)]=seq.mean(1)
                    seq=preprocess_sequence(seq,recs)''')
replace("            start=0","            raw=np.empty_like(block)\n            start=0")
replace("            del block","            del block,raw")
replace("    base = scores.argmax(1)",'''    base = scores.argmax(1)
    seed=fold_index//6
    variants={}
    for key,maps in transforms(raw[va],va):
        alt=((maps-mu)/sd).astype(float)
        alt_base=model.decision_function(alt@x.T).argmax(1)
        variants[key]=(alt,alt_base)''')
replace("                score[test]=scores_by_method[\"D\"]",'''                score[test]=scores_by_method["D"]
                # Only the current target run changes. Never transform calibration.
                for key,(alt,alt_base) in variants.items():
                    alt_at=(patches(alt[test])@aligned).sum(0).ravel()+bias
                    new=recenter(ac+z@delta_aligned,alt_at+alt[test]@delta_aligned)
                    b0=alt_base[test]
                    predictions[key][seed,va[test]]=np.where(b0>=2,np.where(new>=0,2,3),b0)''')
replace("                evaluate_fold(i,block)","                fold_index=i\n                evaluate_fold(i,block)")
code+=analysis
compile(code,"pairs.py","exec")
(dest/"pairs.py").write_text(code)
(dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
