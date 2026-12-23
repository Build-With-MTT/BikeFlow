import math
from numbers import Real
import pandas as pd

def predict(m,row):
 for k,lo,hi in [('hr',0,23),('weekday',0,6),('holiday',0,1),('workingday',0,1),('season',1,4),('weathersit',1,4),('temp',0,1),('hum',0,1),('windspeed',0,1),('mnth',1,12)]:
  v=row.get(k)
  if not isinstance(v,Real) or not math.isfinite(v) or not lo<=v<=hi or (k not in ['temp','hum','windspeed'] and int(v)!=v): raise ValueError(f'{k}: expected {lo} to {hi}')
 x=pd.DataFrame([row],columns=m['features']); return float(m['reg'].predict(x)[0]),int(m['clf'].predict(x)[0])
