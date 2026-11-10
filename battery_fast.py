from pathlib import Path
import io, zipfile, sqlite3, json, uuid
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

IDS=['B0005','B0006','B0007','B0018']
FEATURES=['voltage_start_v','voltage_end_v','voltage_mean_v','voltage_slope_v_s','temp_start_c','temp_rise_c','temp_mean_c','current_mean_a']
OUT=Path('battery_app_results')

def get_mats(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        found={Path(n).stem:z.read(n) for n in z.namelist() if Path(n).stem in IDS and n.lower().endswith('.mat')}
        if found:return found
        for n in z.namelist():
            if n.lower().endswith('.zip') and 'FY08Q4' in n:return get_mats(z.read(n))
    raise ValueError('NASA FY08Q4가 들어 있는 원본 ZIP이 필요합니다.')

def features(df):
    cols=['time_s','voltage_v','current_a','temperature_c']
    if not set(cols)<=set(df.columns):raise ValueError('필수 열: '+', '.join(cols))
    a=df[cols].apply(pd.to_numeric,errors='coerce').to_numpy()
    if len(a)<10 or not np.isfinite(a).all():raise ValueError('10개 이상 유효한 행이 필요하며 결측/문자/무한값은 허용하지 않습니다.')
    t,v,i,c=a.T
    if not (np.diff(t)>0).all():raise ValueError('시간은 중복 없이 증가해야 합니다.')
    # NASA 약 2 A 방전 시작 후 600초의 고정 구간만 사용합니다.
    starts=np.flatnonzero(i < -1.0)
    if not len(starts):raise ValueError('NASA와 같은 부호의 방전 전류(음수) 기록이 필요합니다.')
    start=int(starts[0]); rel=t-t[start]
    mask=(rel>=0)&(rel<=600)
    if rel[-1]<600:raise ValueError('방전 시작 후 최소 600초 기록이 필요합니다.')
    tt=rel[mask]; vv=v[mask]; ii=i[mask]; cc=c[mask]
    if len(tt)<10 or tt[-1]<580 or np.max(np.diff(tt))>60:raise ValueError('초기 600초 구간의 샘플 수/시간 간격이 부족합니다.')
    if not ((ii>=-2.3)&(ii<=-1.7)).all():raise ValueError('초기 구간은 약 2 A 정전류 방전(-2.3~-1.7 A)이어야 합니다.')
    return dict(zip(FEATURES,[vv[0],np.interp(600,rel[start:],v[start:]),vv.mean(),np.polyfit(tt,vv,1)[0],cc[0],np.interp(600,rel[start:],c[start:])-cc[0],cc.mean(),ii.mean()]))

def build(zip_path):
    OUT.mkdir(exist_ok=True)
    mats=get_mats(Path(zip_path).read_bytes());rows=[];skips=[];examples={}
    for bid in IDS:
        cycles=loadmat(io.BytesIO(mats[bid]),simplify_cells=True)[bid]['cycle']
        ref=None;n=0
        for cy in cycles:
            if cy['type']!='discharge':continue
            n+=1;d=cy['data'];q=float(d['Capacity'])
            if not np.isfinite(q) or q<=0:raise ValueError('용량 이상: '+bid)
            if ref is None:ref=q
            df=pd.DataFrame({'time_s':d['Time'],'voltage_v':d['Voltage_measured'],'current_a':d['Current_measured'],'temperature_c':d['Temperature_measured']})
            try:f=features(df)
            except ValueError as e:skips.append({'battery_id':bid,'discharge_index':n,'reason':str(e)});continue
            rows.append(dict(battery_id=bid,discharge_index=n,initial_capacity_ah=ref,capacity_ah=q,soh_pct=q/ref*100,**f))
            examples[f'{bid} / 방전 {n}']=dict(df=df,ref=ref,capacity=q)
    data=pd.DataFrame(rows);pd.DataFrame(skips,columns=['battery_id','discharge_index','reason']).to_csv(OUT/'excluded_records.csv',index=False,encoding='utf-8-sig')
    if set(data.battery_id)!=set(IDS):raise ValueError('4개 셀의 학습 데이터가 모두 필요합니다.')
    scores=[];predictions=[]
    for held in IDS:
        train=data[data.battery_id!=held];test=data[data.battery_id==held]
        baseline=LinearRegression().fit(train[['discharge_index']],train.soh_pct)
        models=[('사이클수 선형회귀',baseline,['discharge_index']),('초기600초 RandomForest',RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=42,n_jobs=-1),FEATURES)]
        for name,model,cols in models:
            if name!='사이클수 선형회귀':model.fit(train[cols],train.soh_pct)
            p=model.predict(test[cols]);mae=mean_absolute_error(test.soh_pct,p)
            scores.append(dict(test_battery=held,model=name,records=len(test),mae_percentage_points=mae,rmse_percentage_points=float(np.sqrt(mean_squared_error(test.soh_pct,p)))))
            if cols==FEATURES:
                for idx,pred in zip(test.index,p):predictions.append(dict(battery_id=held,discharge_index=int(data.loc[idx,'discharge_index']),actual_soh=data.loc[idx,'soh_pct'],predicted_soh=float(pred)))
    final=RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=42,n_jobs=-1).fit(data[FEATURES],data.soh_pct)
    bounds={f:[float(data[f].min()),float(data[f].max())] for f in FEATURES}
    scores=pd.DataFrame(scores);predictions=pd.DataFrame(predictions)
    mae=float(np.mean(np.abs(predictions.actual_soh-predictions.predicted_soh)))
    package={'model':final,'bounds':bounds,'validation_mae_pp':mae,'version':'rf600_v1'}
    joblib.dump(package,OUT/'soh_model.joblib')
    data.to_csv(OUT/'features.csv',index=False,encoding='utf-8-sig');scores.to_csv(OUT/'validation.csv',index=False,encoding='utf-8-sig');predictions.to_csv(OUT/'held_out_predictions.csv',index=False,encoding='utf-8-sig')
    with sqlite3.connect(OUT/'battery.db') as con:
        data.to_sql('training_features',con,if_exists='replace',index=False)
        scores.to_sql('validation',con,if_exists='replace',index=False)
        con.execute('CREATE TABLE IF NOT EXISTS evaluations (evaluation_id TEXT PRIMARY KEY, created_at TEXT, battery_name TEXT, mode TEXT, initial_capacity_ah REAL, current_capacity_ah REAL, soh_pct REAL, estimated_capacity_ah REAL, minimum_soh REAL, minimum_capacity_ah REAL, result TEXT, reasons TEXT, model_version TEXT, features_json TEXT)')
    return data,scores,predictions,package,examples

def evaluate(package,name,ref,minimum_soh,minimum_capacity,current=None,df=None,source_note=''):
    if not name.strip() or not np.isfinite(ref) or ref<=0:raise ValueError('배터리 이름과 양수인 초기 기준 용량이 필요합니다.')
    if not (0<=minimum_soh<=100) or not np.isfinite(minimum_capacity) or minimum_capacity<0:raise ValueError('문턱값 범위를 확인하세요.')
    f={};reasons=[]
    if current is not None:
        if not np.isfinite(current) or current<=0:raise ValueError('현재 측정 용량은 양수여야 합니다.')
        soh=100*current/ref;mode='측정 용량 기반';margin=0;capacity=current
    else:
        if df is None:raise ValueError('측정 CSV가 필요합니다.')
        f=features(df);soh=float(package['model'].predict(pd.DataFrame([f])[FEATURES])[0]);mode='모델 추정';margin=package['validation_mae_pp'];capacity=ref*soh/100
    outside=[k for k,val in f.items() if val<package['bounds'][k][0] or val>package['bounds'][k][1]]
    if outside:
        result='판단 보류';reasons.append('학습 특징 범위 밖: '+', '.join(outside))
    elif soh<minimum_soh or capacity<minimum_capacity:
        result='시나리오 조건 미충족';reasons.append('설정한 SOH 또는 셀 용량 조건 미충족')
    elif mode=='모델 추정' and (soh-margin<minimum_soh or ref*(soh-margin)/100<minimum_capacity):
        result='추가 검토';reasons.append('검증 MAE를 이용한 임시 경계 구간에 해당(신뢰구간 아님)')
    else:
        result='시나리오상 재사용 검토 후보';reasons.append('설정한 용량 관련 조건 충족. 출력·수명·안전성은 미평가')
    reasons.append('임시 시연 규칙: 공식 ESS 합격 기준 아님')
    if mode=='측정 용량 기반':reasons.append('용량만 평가했으며 전압·전류·온도는 평가하지 않음')
    if source_note:reasons.append(source_note)
    rec=dict(evaluation_id=str(uuid.uuid4()),created_at=datetime.now(timezone.utc).isoformat(),battery_name=name,mode=mode,initial_capacity_ah=float(ref),current_capacity_ah=float(current) if current is not None else None,soh_pct=soh,estimated_capacity_ah=capacity,minimum_soh=float(minimum_soh),minimum_capacity_ah=float(minimum_capacity),result=result,reasons=' / '.join(reasons),model_version=package['version'] if mode=='모델 추정' else 'capacity_formula_v1',features_json=json.dumps(f,ensure_ascii=False))
    with sqlite3.connect(OUT/'battery.db') as con:pd.DataFrame([rec]).to_sql('evaluations',con,if_exists='append',index=False)
    return rec
