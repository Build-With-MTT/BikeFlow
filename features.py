from sklearn.base import BaseEstimator, TransformerMixin
class Interactions(BaseEstimator, TransformerMixin):
 def fit(self,X,y=None): return self
 def transform(self,X):
  X=X.copy(); X['hour_workday']=X.hr.astype(str)+'_'+X.workingday.astype(str); X['hour_season']=X.hr.astype(str)+'_'+X.season.astype(str); return X
