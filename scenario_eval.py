import json,hashlib,sqlite3,uuid
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import battery_fast as core

def assess(package,name,ref,load_a,hours,usable_fraction,current=None,df=None):
    vals=[ref,load_a,hours,usable_fraction]
    if not name.strip() or not all(np.isfinite(v) and v>0 for v in vals) or usable_fraction>1:
        raise ValueError('이름과 양수인 입력값이 필요하며 사용 가능 비율은 0~1 범위입니다.')
    required=load_a*hours/usable_fraction
    f={};outside=[]
    if current is not None:
        if not np.isfinite(current) or current<=0:raise ValueError('현재 용량은 양수여야 합니다.')
        q=float(current);soh=q/ref*100;mode='측정 용량 기반';margin=0.;version='capacity_formula_v2'
    else:
        if df is None:raise ValueError('CSV가 필요합니다.')
        f=core.features(df)
        soh=float(package['model'].predict(pd.DataFrame([f])[core.FEATURES])[0])
        q=ref*soh/100;mode='모델 추정';margin=float(package['validation_mae_pp']);version=package['version']
        outside=[k for k,v in f.items() if not package['bounds'][k][0]<=v<=package['bounds'][k][1]]
    usable=q*usable_fraction
    # 오차 경계는 문턱값 양쪽에 적용. MAE는 확률적 신뢰구간이 아닙니다.
    delta=ref*margin/100
    if outside:result='판단 보류';reason='학습 특징 범위 밖: '+', '.join(outside)
    elif current is None and q-delta<required<=q+delta:
        result='추가 검토';reason='필요 용량이 추정 오차 참고 경계 안에 있습니다. MAE 경계는 신뢰구간이 아닙니다.'
    elif q>=required:result='가상 시나리오 용량 조건 충족';reason='설정한 사용 가능 비율을 적용한 용량이 요구 전하량 이상입니다.'
    else:result='가상 시나리오 용량 조건 미충족';reason='설정한 사용 가능 비율을 적용한 용량이 요구 전하량보다 작습니다.'
    reason+=' 실제 출력·안전성·수명은 미평가. 시험 부하에서 얻은 용량의 단순 환산이며 가상 부하 성능을 보장하지 않습니다.'
    rec=dict(evaluation_id=str(uuid.uuid4()),created_at=datetime.now(timezone.utc).isoformat(),battery_name=name,mode=mode,initial_capacity_ah=float(ref),current_capacity_ah=float(current) if current is not None else None,soh_pct=soh,estimated_capacity_ah=q,minimum_soh=0.,minimum_capacity_ah=required,result=result,reasons=reason,model_version=version,features_json=json.dumps(f,ensure_ascii=False))
    policy={'rule_version':'scenario_charge_budget_v2','load_current_a':load_a,'duration_h':hours,'usable_fraction':usable_fraction,'required_cell_capacity_ah':required,'available_charge_ah':usable,'estimated_duration_h':usable/load_a,'reference_soh':'첫 유효 방전 용량 대비','minimum_soh_filter':None,'threshold_origin':'교육용 운용 가정. 공식 ESS 합격 기준 아님','model_version':version,'mae_reference_pp':margin,'literature':'Gharebaghi et al., Energies 2025,18(1),42, sections 2.1–2.3; https://doi.org/10.3390/en18010042','unassessed':['실제 운용 부하 성능','에너지·출력','내부저항','절연','열적 안전성','장기 수명']}
    raw=json.dumps(policy,ensure_ascii=False,sort_keys=True)
    with sqlite3.connect(core.OUT/'battery.db') as con:
        cols=list(rec)
        con.execute('INSERT INTO evaluations ('+','.join(cols)+') VALUES ('+','.join('?' for _ in cols)+')',tuple(rec.values()))
        con.execute('INSERT INTO evaluation_policies VALUES (?,?,?)',(rec['evaluation_id'],hashlib.sha256(raw.encode()).hexdigest()[:16],raw))
    return rec,policy
