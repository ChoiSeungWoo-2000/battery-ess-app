from pathlib import Path
import io,json,hashlib,zipfile,sqlite3
import streamlit as st
import pandas as pd
import joblib
import battery_fast as core
from scenario_eval import assess
import cloud_store

st.set_page_config(page_title='배터리 재사용 후보 평가',layout='wide')
# 모든 데이터 로딩·업로드·조회보다 먼저 접근 제한
import hmac
try:
 expected_password = str(st.secrets['APP_PASSWORD'])
except Exception:
 st.error('관리자가 비공개 설정에 APP_PASSWORD를 등록해야 합니다.')
 st.stop()
if not expected_password or len(expected_password)<12:
 st.error('접근 비밀번호는 12자 이상으로 설정하세요.')
 st.stop()
if not st.session_state.get('access_allowed',False):
 with st.form('access_gate'):
  supplied_password=st.text_input('공유 접근 비밀번호',type='password')
  login_clicked=st.form_submit_button('접속')
 if login_clicked:
  if hmac.compare_digest(supplied_password.encode(),expected_password.encode()):
   st.session_state['access_allowed']=True
   st.rerun()
  else:st.error('비밀번호가 맞지 않습니다.')
 st.stop()
if st.sidebar.button('로그아웃'):
 st.session_state.clear()
 st.rerun()
st.sidebar.caption('팀 공유 작업 공간: 접속자는 팀 전체 이력을 조회합니다. 개인정보·비밀 데이터는 입력하지 마세요.')

ROOT=Path(__file__).parent
core.OUT=ROOT/'battery_app_results'; core.OUT.mkdir(exist_ok=True)
st.title('배터리 ESS 재사용 후보 평가')
st.warning('교육용 셀 수준 용량 선별입니다. 실제 ESS 적합성·안전성 인증이 아닙니다. 운용 조건은 교육용 가정이며 용량 예산만 비교합니다.')
st.caption('NASA 초기 약 2 A 방전 600초 데이터에 한정. 출력·수명·절연·열적 안전성은 미평가합니다.')

st.sidebar.info('배포 버전은 관리자가 저장소에 올린 모델만 사용합니다. 모델 ZIP 업로드는 비활성화했습니다.')

modelpath=core.OUT/'soh_model.joblib'
if not modelpath.exists():
 st.info('관리자가 battery_app_results/soh_model.joblib 파일을 저장소에 추가해야 합니다.')
 st.stop()
try:package=joblib.load(modelpath)
except Exception as e:
 st.error('모델을 읽지 못했습니다. Colab과 로컬 scikit-learn 버전 차이일 수 있습니다. 오류를 전달해주세요: '+str(e));st.stop()
with sqlite3.connect(core.OUT/'battery.db') as con:
 con.execute('CREATE TABLE IF NOT EXISTS evaluations (evaluation_id TEXT PRIMARY KEY, created_at TEXT, battery_name TEXT, mode TEXT, initial_capacity_ah REAL, current_capacity_ah REAL, soh_pct REAL, estimated_capacity_ah REAL, minimum_soh REAL, minimum_capacity_ah REAL, result TEXT, reasons TEXT, model_version TEXT, features_json TEXT)')
 con.execute('CREATE TABLE IF NOT EXISTS evaluation_policies (evaluation_id TEXT PRIMARY KEY, policy_id TEXT, policy_json TEXT)')
st.caption('사용 중인 모델: '+str(package['version'])+' | 학습은 실행하지 않고 저장된 모델을 사용합니다.')
t1,t2,t3=st.tabs(['입력·평가','이력·백업','모델 검증'])
with t1:
 with st.form('evaluation'):
  name=st.text_input('배터리 이름','테스트 배터리')
  ref=st.number_input('초기 기준 용량 (Ah)',min_value=0.001,value=1.8,format='%.4f')
  mode=st.selectbox('입력 방식',['현재 측정 용량 직접 입력','측정 CSV로 SOH 추정'])
  current=st.number_input('현재 방전 용량 (Ah) — 직접 입력 방식에서만 사용',min_value=0.001,value=1.62,format='%.4f')
  f=st.file_uploader('측정 CSV — CSV 방식에서만 사용',type=['csv'])
  st.caption('필수 열: time_s, voltage_v, current_a, temperature_c. 방전 전류는 음수, 초기 600초 구간이 필요합니다.')
  load_a=st.number_input('가상 셀당 요구 전류 (A)',min_value=0.01,value=1.0)
  hours=st.number_input('가상 공급 시간 (시간)',min_value=0.01,value=1.0)
  usable_pct=st.number_input('사용 가능 용량 비율 (%)',min_value=1.,max_value=100.,value=80.)
  st.caption('비율은 SOC 운용 폭·여유분을 단순 표현한 가정이며 SOH나 에너지 효율이 아닙니다. 필요 용량 = 전류 × 시간 ÷ (비율/100).')
  submit=st.form_submit_button('분석하고 DB에 저장')
 if submit:
  try:
   df=None
   if mode.startswith('측정 CSV'):
    if f is None:raise ValueError('측정 CSV 파일을 선택하세요.')
    df=pd.read_csv(f)
   rec,policy=assess(package,name,ref,load_a,hours,usable_pct/100,current=current if df is None else None,df=df)
   st.session_state['last_policy']=policy
   st.session_state['last_result']=rec
   st.session_state['last_df']=df
   try:
    cloud_store.save(st.secrets,rec,policy)
    st.success('로컬 DB와 Supabase 저장 완료')
    st.session_state['cloud_pending']=False
   except Exception as cloud_error:
    st.session_state['cloud_pending']=True
    st.warning('로컬 저장은 완료했습니다. 외부 DB 저장은 실패했습니다: '+str(cloud_error))
  except Exception as e:st.error(str(e))
 if 'last_result' in st.session_state:
  rec=st.session_state['last_result'];st.subheader(rec['result'])
  a,b=st.columns(2);a.metric('SOH',f"{rec['soh_pct']:.2f}%");b.metric('현재 용량 (측정 또는 추정)',f"{rec['estimated_capacity_ah']:.3f} Ah")
  st.write('산출 방식: '+rec['mode']);st.write(rec['reasons'])
  policy=st.session_state.get('last_policy',{})
  if policy:
   st.metric('시나리오 필요 셀 용량',f"{policy['required_cell_capacity_ah']:.3f} Ah")
   st.write(f"가용 전하량: {policy['available_charge_ah']:.3f} Ah / 단순 환산 공급 시간: {policy['estimated_duration_h']:.2f} 시간")
   st.json(policy)
  df=st.session_state.get('last_df')
  if df is not None:
   for col in ['voltage_v','current_a','temperature_c']:
    st.line_chart(df.set_index('time_s')[[col]])
with t2:
 st.subheader('Supabase 연결')
 st.caption('팀 공유 이력입니다. 같은 비밀번호를 사용하는 접속자는 전체 팀 이력을 조회할 수 있습니다.')
 if st.button('외부 DB 연결 확인·최근 100건 조회'):
  try:
   remote=cloud_store.recent(st.secrets)
   st.success('외부 DB 연결 성공: '+str(len(remote))+'건 조회')
   st.dataframe(pd.DataFrame(remote),use_container_width=True)
   st.download_button('외부 DB 최근 100건 CSV',pd.DataFrame(remote).to_csv(index=False).encode('utf-8-sig'),'cloud_history.csv')
  except Exception as cloud_error:
   st.error(str(cloud_error))
 if st.session_state.get('cloud_pending',False) and st.button('마지막 평가 외부 저장 재시도'):
  try:
   cloud_store.save(st.secrets,st.session_state['last_result'],st.session_state['last_policy'])
   st.session_state['cloud_pending']=False
   st.success('외부 저장 완료')
  except Exception as cloud_error:st.error(str(cloud_error))
 st.caption('아래 표·백업은 기존 로컬 SQLite입니다. 외부 DB의 과거 이력을 자동 가져오지는 않습니다.')
 with sqlite3.connect(core.OUT/'battery.db') as con:
  history=pd.read_sql_query('SELECT * FROM evaluations ORDER BY created_at DESC',con)
 st.dataframe(history,use_container_width=True)
 with sqlite3.connect(core.OUT/'battery.db') as con:
  policies=pd.read_sql_query('SELECT * FROM evaluation_policies',con)
 st.caption('기존 이력은 당시 규칙 그대로 보존됩니다. 새 평가 기준 상세:')
 st.dataframe(policies,use_container_width=True)
 st.download_button('이력 CSV 다운로드',history.to_csv(index=False).encode('utf-8-sig'),'evaluation_history.csv')
 st.caption('배포 서버의 로컬 이력은 임시입니다. 영구 이력은 위 Supabase 조회에서 확인하세요.')
with t3:
 p=core.OUT/'B0018_independent_test.csv'
 if p.exists():
  test=pd.read_csv(p);st.caption('저장된 B0018 개발 검증 결과입니다. 현재 모델과 일치 여부를 확인하세요. 최종 독립 외부검증은 아닙니다.')
  st.line_chart(test.set_index('discharge_index')[['actual_soh_pct','predicted_soh_pct']]);st.dataframe(test)
 else:st.info('3단계의 B0018_independent_test.csv를 포함하는 결과 ZIP을 가져오세요.')
