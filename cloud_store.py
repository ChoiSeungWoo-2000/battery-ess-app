"""서버 전용 Supabase REST 저장. 비밀키를 브라우저에 전송하지 않습니다."""
import json
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError

def call(config,method,query='',payload=None):
    url=str(config['SUPABASE_URL']).rstrip('/')
    if not url.startswith('https://'):raise ValueError('Supabase URL은 https://로 시작해야 합니다.')
    key=str(config['SUPABASE_SECRET_KEY'])
    headers={'apikey':key,'Content-Type':'application/json','Prefer':'resolution=ignore-duplicates,return=minimal'}
    if key.startswith('eyJ'):headers['Authorization']='Bearer '+key
    body=None if payload is None else json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
    req=Request(url+'/rest/v1/battery_evaluations'+query,data=body,headers=headers,method=method)
    try:
        with urlopen(req,timeout=20) as response:
            raw=response.read()
            return json.loads(raw) if raw else None
    except HTTPError as e:
        raise RuntimeError('외부 DB 응답 오류 '+str(e.code)+'. URL·키·테이블 권한을 확인하세요.') from None
    except (URLError,TimeoutError):
        raise RuntimeError('외부 DB 연결 시간 초과 또는 네트워크 오류. 로컬 기록은 유지됩니다.') from None

def save(config,record,policy):
    payload={'evaluation_id':record['evaluation_id'],'created_at':record['created_at'],'battery_name':record['battery_name'],'evaluation_data':record,'policy_data':policy}
    call(config,'POST','?on_conflict=evaluation_id',payload)

def recent(config):
    return call(config,'GET','?select=evaluation_id,created_at,battery_name,evaluation_data,policy_data&order=created_at.desc&limit=100')
