"""Package the unchanged D5 confidence replay and specialist on Kaggle."""
import json
from pathlib import Path

scripts = Path(__file__).resolve().parent
root = scripts.parent / "findings_2026-08-18_interpretation/kaggle"
src = root / "confidence"
dest = root / "specialist"
dest.mkdir(exist_ok=True)
meta = json.loads((src / "kernel-metadata.json").read_text())
meta.update(id="kazmirfahrierniloy/thesis-arm-specialist", title="Thesis Arm Specialist",
            code_file="specialist.py")
code = (src / "confidence.py").read_text().split("def summarize(accept,mask):")[0]
def replace(old, new):
    global code
    assert code.count(old)==1, old
    code=code.replace(old,new)

replace("arm_score=np.full(shape,np.nan)", "personal_scores=np.full((*shape,4),np.nan)")
replace("    score=np.full(len(va),np.nan)", """    score=np.full(len(va),np.nan)
    ridge=np.full((len(va),4),np.nan)""")
replace('                score[test]=scores_by_method["D"]', '''                score[test]=scores_by_method["D"]
                # Fit four class ridge on the other five labeled runs only.
                center=v[cal].mean(0)
                u=v[cal]-center
                gram=u@u.T
                penalty=np.trace(gram)/len(cal)
                assert penalty>0
                alpha=np.linalg.solve(gram+penalty*np.eye(len(cal)),np.eye(4)[labels]-.25)
                ridge[test]=((v[test]-center)@u.T)@alpha''')
replace(".min(1),np.abs(score)", ".min(1),ridge")
replace("arm_score[s,va]", "personal_scores[s,va]")
code += (scripts / "specialist_kaggle.py").read_text()
compile(code, "specialist.py", "exec")
(dest / "specialist.py").write_text(code)
(dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
