from pathlib import Path
import json, html
import streamlit as st
import pandas as pd, joblib, plotly.express as px, plotly.graph_objects as go
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='BikeFlow | Mobility intelligence',page_icon='🚲',layout='wide')
st.markdown('''<style>
.stApp{background:#f5f7fa;color:#172b3b}.block-container{max-width:100%!important;padding:2rem 3rem 4rem!important} [data-testid="stSidebar"]{background:#fff;border-right:1px solid #e2e8f0} [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:1rem} [data-testid="stMetric"]{background:white;border:1px solid #e2e8f0;border-radius:16px;padding:20px;min-height:110px} [data-testid="stMetricValue"]{font-weight:700} .hero{background:linear-gradient(115deg,#102e40,#126b65);color:white;padding:30px 36px;border-radius:20px;margin-bottom:18px;animation:enter .4s ease}.hero h1{color:white;font-size:2.2rem;margin:8px 0}.hero p{color:#d3e9e6;margin:0}.eyebrow{font-size:11px;letter-spacing:2px;font-weight:700}.brand{font-size:26px;font-weight:800;color:#126b65}.stButton button,.stDownloadButton button,.stFormSubmitButton button{border-radius:10px;font-weight:650;min-height:44px}.stButton button:hover,.stDownloadButton button:hover{box-shadow:0 4px 14px #126b6522} [data-testid="stPlotlyChart"]{background:white;border-radius:16px;border:1px solid #e2e8f0;padding:8px} @keyframes enter{from{opacity:.4;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}} @media(max-width:700px){.block-container{padding:1rem!important}.hero{padding:20px}.hero h1{font-size:1.6rem}} @media(prefers-reduced-motion:reduce){*{animation:none!important}}
</style>''',unsafe_allow_html=True)
@st.cache_resource
def load():
 if not (ROOT/'model/models.joblib').exists():
  from train_model import train
  train()
 return joblib.load(ROOT/'model/models.joblib')
@st.cache_data
def data(): return pd.read_csv(ROOT/'data/hour.csv',parse_dates=['dteday'])
m=load(); d=data(); q=m['metrics']; cutoff=m['cutoff']; palette=['#087f79','#5478c7','#e4a34d','#a56bc3']
def chart(fig):
 fig.update_layout(template='plotly_white',colorway=palette,margin=dict(l=25,r=25,t=55,b=30),font=dict(family='Arial',size=13,color='#24384a'),legend=dict(orientation='h',y=-.18),hoverlabel=dict(bgcolor='white'),paper_bgcolor='white',plot_bgcolor='white')
 st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False,'scrollZoom':True})
def hero(title,desc): st.markdown(f'<div class="hero"><div class="eyebrow">BIKEFLOW / MOBILITY INTELLIGENCE</div><h1>{title}</h1><p>{desc}</p></div>',unsafe_allow_html=True)
def metrics(items):
 for c,(label,value) in zip(st.columns(len(items)),items): c.metric(label,value)
def line(frame,x,y,**kw): return px.line(frame,x=x,y=y,color_discrete_sequence=palette,**kw)
with st.sidebar:
 st.markdown('<div class="brand">◈ BikeFlow</div>',unsafe_allow_html=True); st.caption('OPERATIONS WORKSPACE');
 page=st.radio('Navigate',['Overview','Demand planner','Historical analytics','Model evaluation','Data quality','Verification'],format_func=lambda x: {'Overview':'◉  Overview','Demand planner':'↗  Demand planner','Historical analytics':'▥  Historical analytics','Model evaluation':'◎  Model evaluation','Data quality':'✓  Data quality','Verification':'◇  Verification'}[x],label_visibility='collapsed'); st.divider(); st.caption('Historical observations · 2011–2012'); st.caption('Capacity scenario: 100 rentals/hour')
if page=='Overview':
 hero('Operations overview','Understand rental patterns and plan capacity with historical evidence.')
 metrics([('Hourly observations',f'{len(d):,}'),('Average demand',f'{d.cnt.mean():.1f}/h'),('Capacity scenario',f'{cutoff}/h'),('Hours above threshold',f'{(d.cnt>=cutoff).mean():.1%}')])
 a,b=st.columns([2,1]);
 with a:
  g=d.assign(Day=d.workingday.map({0:'Non-working day',1:'Working day'})).groupby(['hr','Day'],as_index=False).cnt.mean(); chart(line(g,'hr','cnt',color='Day',title='Demand by hour and day type',labels={'hr':'Hour','cnt':'Average rentals/hour'}))
 with b:
  chart(px.pie(names=['Below threshold','At or above threshold'],values=[int((d.cnt<cutoff).sum()),int((d.cnt>=cutoff).sum())],hole=.68,title='Historical capacity exposure',color_discrete_sequence=palette))
 chart(line(d.groupby('dteday',as_index=False).cnt.sum(),'dteday','cnt',title='Daily rental history',labels={'dteday':'Date','cnt':'Rentals/day'})); st.caption('Historical data, not live fleet telemetry.')
elif page=='Demand planner':
 hero('Demand planner','Estimate hourly rentals and independently assess capacity risk.')
 days=['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday']; seasons=['Winter','Spring','Summer','Fall']; weather=['Clear / partly cloudy','Mist / cloudy','Light rain or snow','Severe precipitation'];
 with st.form('planner'):
  a,b,c=st.columns(3); hr=a.number_input('Hour (0–23)',0,23,8); weekday=a.selectbox('Weekday',range(7),format_func=lambda i:days[i]); holiday=a.checkbox('Public holiday'); mnth=b.selectbox('Month',range(1,13)); season=b.selectbox('Season',range(1,5),format_func=lambda i:seasons[i-1]); w=b.selectbox('Weather',range(1,5),format_func=lambda i:weather[i-1]); temp=c.slider('Temperature (normalized 0–1)',0.,1.,.5); hum=c.slider('Humidity (normalized 0–1)',0.,1.,.6); wind=c.slider('Wind speed (normalized 0–1)',0.,1.,.2); submit=st.form_submit_button('Run demand prediction',type='primary',use_container_width=True)
 if submit:
  from prediction import predict
  try:
   row=dict(zip(m['features'],[hr,weekday,int(holiday),int(weekday not in (0,6) and not holiday),season,w,temp,hum,wind,mnth])); estimate,alert=predict(m,row)
  except ValueError as e: st.error(str(e))
  else:
   metrics([('Estimated rentals/hour',f'{estimate:.1f}'),('Classifier decision',m['labels'][alert]),('Capacity scenario',f'{cutoff}/h')]); chart(go.Figure(go.Bar(x=['Estimate','Threshold'],y=[estimate,cutoff],marker_color=palette[:2])).update_layout(title='Estimated demand vs capacity',yaxis_title='Rentals/hour')); st.caption('Linear Regression · '+q['selected']);
   if (estimate>=cutoff)!=bool(alert): st.warning('Models disagree because they optimize different objectives. Check inventory and local demand.')
   if estimate<0: st.warning('Negative regression estimate: do not interpret as physical demand.')
 st.caption('Historical patterns may not represent current demand. Threshold is a planning assumption, not measured fleet inventory.')
elif page=='Historical analytics':
 hero('Historical analytics','Explore actual demand by time, weather and operating conditions.')
 a,b=st.columns(2); years=a.multiselect('Year',[2011,2012],default=[2011,2012]); months=b.multiselect('Month',list(range(1,13)),default=list(range(1,13))); f=d[d.dteday.dt.year.isin(years)&d.mnth.isin(months)]
 if f.empty: st.info('Select at least one year and month with observations.'); st.stop()
 metrics([('Observations',f'{len(f):,}'),('Total rentals',f'{f.cnt.sum():,}'),('Average hourly rentals',f'{f.cnt.mean():.1f}')]); a,b=st.columns(2)
 with a: chart(px.density_heatmap(f,x='hr',y='weekday',z='cnt',histfunc='avg',title='Hourly demand heatmap',color_continuous_scale='Teal',labels={'hr':'Hour','weekday':'Weekday (0 = Sun)','cnt':'Rentals/hour'}))
 with b: chart(px.scatter_3d(f.groupby(['hr','weathersit'],as_index=False).cnt.mean(),x='hr',y='weathersit',z='cnt',color='cnt',color_continuous_scale='Teal',title='Interactive 3D demand landscape',labels={'hr':'Hour','weathersit':'Weather code','cnt':'Rentals/hour'}))
 chart(line(f.groupby('dteday',as_index=False).cnt.sum(),'dteday','cnt',title='Filtered daily rentals')); st.download_button('Export filtered data',f.to_csv(index=False),'observations.csv',mime='text/csv')
elif page=='Model evaluation':
 hero('Model performance','Compare validation results and inspect independent test performance.')
 metrics([('Baseline validation MAE',f"{q['baseline_mae']:.2f}"),('Regression validation MAE',f"{q['validation_mae']:.2f}"),('Regression test MAE',f"{q['test_mae']:.2f}")]); st.caption('MAE: rentals/hour; lower is better.')
 a,b=st.columns([2,1]); scores=pd.DataFrame(q['validation']);
 with a: chart(px.bar(scores,x='model',y=['recall','precision','accuracy','f1'],barmode='group',title='Classifier validation comparison').update_yaxes(tickformat='.0%',range=[0,1]))
 with b: chart(px.bar(x=['Median baseline','Linear regression'],y=[q['baseline_mae'],q['validation_mae']],title='Validation error',labels={'x':'Model','y':'MAE (rentals/hour)'},color_discrete_sequence=palette))
 st.success(f"Selected: {q['selected']} — highest validation recall. Missed shortages are assumed more costly."); metrics([('Test recall',f"{q['test_recall']:.1%}"),('Test accuracy',f"{q['test_accuracy']:.1%}"),('Reserved test rows',f"{q['split'][2]:,}")]); chart(px.imshow(q['confusion'],text_auto=True,x=['Below','Alert'],y=['Below','Alert'],labels={'x':'Predicted','y':'Actual'},title='Independent test confusion matrix',color_continuous_scale='Teal'))
 with st.expander('Detailed model settings and trade-offs'):
  scores['trade-off']=['Linear boundary','High recall; more false alerts','Ensemble; more computation','Nonlinear boundary; slower fitting']; st.dataframe(scores,hide_index=True,use_container_width=True)
elif page=='Data quality':
 hero('Data quality','Inspect completeness, integrity and the training dataset.')
 missing=sum(q['missing'].values()); metrics([('Original records',f"{q['rows_before']:,}"),('Retained records',f"{q['rows_after']:,}"),('Missing cells',f'{missing:,}'),('Duplicate rows',f"{q['duplicates']:,}")]); a,b=st.columns(2)
 with a:
  completeness=pd.DataFrame({'Field':list(q['missing']),'Completeness':[100*(1-v/q['rows_before']) for v in q['missing'].values()]}); chart(px.bar(completeness,x='Completeness',y='Field',orientation='h',title='Field completeness (%)',color_discrete_sequence=palette).update_xaxes(range=[0,105]))
 with b: chart(px.pie(names=['Training','Validation','Test'],values=q['split'],hole=.65,title='Chronological partitions',color_discrete_sequence=palette)); st.info('Distinct hourly records retained. Identifiers and outcome-derived fields excluded from model inputs.')
 with st.expander('Field types and missing values'): st.dataframe(pd.DataFrame({'Field':d.columns,'Type':d.dtypes.astype(str).values,'Missing':d.isna().sum().values}),hide_index=True,use_container_width=True)
 st.subheader('Dataset explorer'); fields=st.multiselect('Visible fields',list(d.columns),default=['dteday','hr','temp','hum','cnt']); st.dataframe(d[fields].head(100),hide_index=True,use_container_width=True); st.download_button('Download original hourly dataset',(ROOT/'data/hour.csv').read_bytes(),'hour.csv',mime='text/csv')
elif page=='Verification':
 hero('Prediction verification','Inspect reproducible held-out examples and input validation.')
 from verify import run_checks
 if st.button('Run verification checks',type='primary',use_container_width=True): st.session_state['checks']=run_checks(m)
 checks=st.session_state.get('checks') or run_checks(m); metrics([('Checks executed',str(len(checks))),('Direct prediction matches',str(sum(x.get('passed',False) for x in checks[:2]))),('Invalid input rejected','Yes' if checks[-1]['passed'] else 'No')]); valid=checks[:2]; chart(px.bar(pd.DataFrame(valid),x='case',y=['actual','estimate'],barmode='group',title='Observed vs estimated rentals',labels={'value':'Rentals/hour'},color_discrete_sequence=palette));
 for x in checks:
  with st.container(border=True):
   st.subheader(x['case']); st.write(('Passed' if x['passed'] else 'Failed')+' — '+x['check']);
   if 'actual' in x: st.write(f"Observed: {x['actual']} · Estimated: {x['estimate']:.2f} · Alert: {m['labels'][x['alert']]}")
   with st.expander('Input details'): st.dataframe(pd.DataFrame([x['inputs']]),hide_index=True,use_container_width=True)
 st.caption('These are Python pipeline checks, not browser automation results. A prediction match does not guarantee a correct forecast.')
