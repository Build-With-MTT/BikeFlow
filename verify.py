from pathlib import Path
import json,joblib,pandas as pd
from prediction import predict
ROOT=Path(__file__).resolve().parent

def run_checks(m):
 d=pd.read_csv(ROOT/'data/hour.csv').drop_duplicates().sort_values(['dteday','hr']).iloc[-m['metrics']['split'][2]:]; results=[]
 for label,subset in [('Below cutoff',d[d.cnt<m['cutoff']]),('At or above cutoff',d[d.cnt>=m['cutoff']])]:
  r=subset.iloc[0]; row={k:float(r[k]) for k in m['features']}; est,alert=predict(m,row); x=pd.DataFrame([row],columns=m['features']); passed=bool(est==m['reg'].predict(x)[0] and alert==m['clf'].predict(x)[0]); results.append(dict(case=label,inputs=row.copy(),actual=int(r.cnt),estimate=est,alert=alert,passed=passed,check='Direct Python agreement' if passed else 'Prediction mismatch'))
 invalid=dict(row,hr=24)
 try: predict(m,invalid)
 except ValueError as e: results.append(dict(case='Invalid hour',inputs=invalid,passed=True,check=str(e)))
 else: results.append(dict(case='Invalid hour',inputs=invalid,passed=False,check='Invalid input accepted'))
 return results
if __name__=='__main__':
 results=run_checks(joblib.load(ROOT/'model/models.joblib')); (ROOT/'model/checks.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2)); assert all(x['passed'] for x in results)
