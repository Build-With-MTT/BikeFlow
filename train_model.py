from pathlib import Path
import pandas as pd, numpy as np, joblib, json, io
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.base import BaseEstimator, TransformerMixin
from features import Interactions
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, recall_score, precision_score, confusion_matrix, accuracy_score, f1_score
ROOT=Path(__file__).resolve().parent
FEATURES=['hr','weekday','holiday','workingday','season','weathersit','temp','hum','windspeed','mnth']
CAT=FEATURES[:6]+['mnth']; NUM=['temp','hum','windspeed']; CUTOFF=100

def train():
 raw=pd.read_csv(ROOT/'data/hour.csv'); buf=io.StringIO(); raw.info(buf=buf)
 d=raw.drop_duplicates().sort_values(['dteday','hr']).reset_index(drop=True); n=len(d); a,b=int(n*.6),int(n*.8)
 x=d[FEATURES]; y=d.cnt; z=(y>=CUTOFF).astype(int)
 assert all(z.iloc[s].nunique()==2 for s in [slice(0,a),slice(a,b),slice(b,None)])
 def pipe(model):
  return make_pipeline(Interactions(),ColumnTransformer([('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),CAT+['hour_workday','hour_season']),('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),NUM)]),model)
 reg=pipe(LinearRegression()).fit(x.iloc[:a],y.iloc[:a]); scores=[]; models={}
 for name,m in [('Logistic Regression',LogisticRegression(max_iter=1000)),('Decision Tree',DecisionTreeClassifier(max_depth=8,random_state=42)),('Random Forest',RandomForestClassifier(n_estimators=120,max_depth=12,random_state=42,n_jobs=2)),('SVM',SVC(C=2))]:
  p=pipe(m).fit(x.iloc[:a],z.iloc[:a]); pred=p.predict(x.iloc[a:b]); models[name]=p; scores.append(dict(model=name,settings=str(m),recall=recall_score(z.iloc[a:b],pred),precision=precision_score(z.iloc[a:b],pred,zero_division=0),accuracy=accuracy_score(z.iloc[a:b],pred),f1=f1_score(z.iloc[a:b],pred)))
 best=max(scores,key=lambda s:(s['recall'],s['precision']))['model']; clf=models[best]; pred=clf.predict(x.iloc[b:]); metrics=dict(rows_before=len(raw),rows_after=n,missing=raw.isna().sum().to_dict(),duplicates=int(raw.duplicated().sum()),info=buf.getvalue(),split=[a,b-a,n-b],class_counts=[z.iloc[s].value_counts().to_dict() for s in [slice(0,a),slice(a,b),slice(b,None)]],validation=scores,selected=best,baseline_mae=mean_absolute_error(y.iloc[a:b],np.full(b-a,y.iloc[:a].median())),validation_mae=mean_absolute_error(y.iloc[a:b],reg.predict(x.iloc[a:b])),test_mae=mean_absolute_error(y.iloc[b:],reg.predict(x.iloc[b:])),test_recall=recall_score(z.iloc[b:],pred),test_accuracy=accuracy_score(z.iloc[b:],pred),confusion=confusion_matrix(z.iloc[b:],pred).tolist(),hourly=d.iloc[:a].groupby('hr').cnt.mean().to_dict())
 (ROOT/'model').mkdir(exist_ok=True); joblib.dump(dict(reg=reg,clf=clf,features=FEATURES,cutoff=CUTOFF,units='rentals/hour',labels={0:'Below capacity',1:'Capacity alert'},metrics=metrics),ROOT/'model/models.joblib'); (ROOT/'model/metrics.json').write_text(json.dumps(metrics,indent=2)); print('BIKEFLOW AI | TRAINING REPORT'); print(buf.getvalue()); print('Missing values:',metrics['missing']); print('Rows before / after:',len(raw),n,'Duplicates:',metrics['duplicates']); print('Chronological partitions:',metrics['split']); print('Class counts:',metrics['class_counts']); print('Training hourly means:',metrics['hourly']); print('Primary metric: recall; precision tie-breaker'); print(pd.DataFrame(scores).to_string(index=False)); print('Selected:',best); print('Missed shortages assumed more costly than unnecessary deliveries.'); print('Baseline validation MAE:',metrics['baseline_mae']); print('Linear Regression validation MAE:',metrics['validation_mae']); print('Linear Regression test MAE:',metrics['test_mae']); print('Test recall:',metrics['test_recall'],'Test accuracy:',metrics['test_accuracy']); print('Confusion matrix:',metrics['confusion']); print('Saved model/models.joblib')
if __name__=='__main__': train()
