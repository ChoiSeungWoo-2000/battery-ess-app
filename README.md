# 🔋 21700 NCA 재사용 배터리 목적별 등급 선별 시스템 (battery-ess-app)

ESS 운용 목적(**피크저감 1C** / **태양광 시간 이동 0.2C**)에 따른 3축 평가 인덱스(에너지·고전류·방전저항)를 기준으로, **단일 방전 측정값(`Q`, `E`, `V_avg`)만으로 배터리 성능 등급(상·중·하)을 실시간 선별**하는 Streamlit 웹 애플리케이션입니다.

- **배포 URL:** https://battery-ess-app-wbkjmpfhsn2mqdpe3hm4jz.streamlit.app

---

## 📁 파일 구조 및 역할

```text
battery-ess-app/
├── app.py                  # 메인 Streamlit 웹 애플리케이션
├── rf_peak_1c.pkl          # 피크저감(1C) 학습 완료 Random Forest 모델
├── rf_solar_02c.pkl        # 태양광 시간 이동(0.2C) 학습 완료 Random Forest 모델
├── train_85_data.csv       # 학습군 85셀 데이터 (환경 불일치 시 자동 재학습용)
├── ext_104_samples.csv     # 외부 검증군 104셀 대표 샘플 데이터 (15건)
├── schema.sql              # Supabase DB 테이블(13개 컬럼) 및 RLS 접근 권한 SQL
├── requirements.txt        # Python 필수 패키지 의존성 목록
└── README.md               # 프로젝트 및 파일 구조 안내 문서
```

| 파일명 | 구분 | 주요 역할 |
| :--- | :---: | :--- |
| **`app.py`** | 메인 실행 파일 | • 좌측 사이드바 UI(시나리오 선택, 직접 입력 / 외부 샘플 불러오기 전환)<br>• 방전용량($Q$)·방전에너지($E$) 기반 평균전압($V_{\text{avg}} = E / Q$) 자동 산출<br>• 시나리오별 Random Forest 모델 호출 및 상·중·하 등급·확률 분포 시각화<br>• 경계 구간 경고(`중` 등급 또는 신뢰도 75% 미만) 및 공통 안전성 안내 출력<br>• Supabase 클라우드 DB(`battery_screening_logs`) 진단 결과 저장 및 최신 15건 이력 조회 |
| **`rf_peak_1c.pkl`** | AI 모델 | • **피크저감(`1C` 단독 방전)** 시나리오용 사전 학습 완료 Random Forest(100트리) 모델<br>• `joblib.load()` 및 `@st.cache_resource`로 메모리에 캐싱하여 실시간 추론 수행 |
| **`rf_solar_02c.pkl`** | AI 모델 | • **태양광 시간 이동(`0.2C` 단독 방전)** 시나리오용 사전 학습 완료 Random Forest(100트리) 모델<br>• `joblib.load()` 및 `@st.cache_resource`로 메모리에 캐싱하여 실시간 추론 수행 |
| **`train_85_data.csv`** | 학습 데이터 | • MATR 학습군 85개 셀(1,032건 진단)의 특징 변수 및 3축 인덱스 정답 라벨 데이터<br>• 서버 환경(`scikit-learn` 버전 차이 등)으로 `.pkl` 로드 실패 시 자동 재학습(`csv_fallback`)에 활용 |
| **`ext_104_samples.csv`** | 검증 샘플 | • 미학습 외부 검증군 104개 셀에서 추출한 대표 검증 샘플 15건 데이터<br>• 웹 앱의 `'외부 검증 104셀 샘플 불러오기'` 기능에서 즉시 테스트용으로 조회 |
| **`schema.sql`** | DB 스키마 | • Supabase `public.battery_screening_logs` 테이블(13개 컬럼) 생성 DDL<br>• 익명/인증 사용자(`anon`, `authenticated`) 대상 `SELECT`, `INSERT` 권한 및 행 수준 보안(RLS) 정책 정의 |
| **`requirements.txt`** | 환경 설정 | • Streamlit Community Cloud 배포 및 로컬 실행에 필요한 라이브러리 명세 (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `supabase`) |
| **`README.md`** | 문서 | • 프로젝트 개요, 파일별 역할 및 실행 방법 안내 |

---

