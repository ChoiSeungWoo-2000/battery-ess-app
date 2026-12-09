# battery-ess-app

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
├── requirements.txt        # Python 필수 패키지 의존성 목록
└── README.md               # 프로젝트 및 파일 구조 안내 문서
