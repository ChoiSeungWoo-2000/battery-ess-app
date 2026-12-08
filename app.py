import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

try:
    from supabase import create_client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False

st.set_page_config(
    page_title="재사용 배터리 목적별 등급 선별 시스템",
    page_icon="🔋",
    layout="wide",
)

GRADE_LABELS = {0: "하 (Low)", 1: "중 (Mid)", 2: "상 (High)"}
GRADE_COLORS = {0: "#D9534F", 1: "#F0AD4E", 2: "#1B5E20"}
GRADE_DESC = {
    0: "해당 활용 목적에 대한 낮은 우선순위 (용량 저하 또는 저항 상승 경향 — 정밀 재평가 또는 타 용도 검토 권장)",
    1: "추가 정밀진단 권장 (등급 경계 구간 — 추가 방전저항 정밀 점검 권장)",
    2: "해당 활용 목적에 대한 우선 선별 후보 (상대적 성능 상위군)",
}
PRIORITY_LABELS = {
    0: "낮은 우선순위",
    1: "추가 정밀진단 권장",
    2: "우선 선별 후보",
}
COMMON_SAFETY_NOTICE = (
    "본 시스템은 단일 방전 기반의 상대적 성능을 평가하는 선별 도구이며, "
    "실제 재사용 적용 전 별도의 안전성 점검(UL 1974 등)이 반드시 필요합니다."
)

FEATS_PEAK = ["rpt_1C_discharge_capacity", "rpt_1C_discharge_energy", "v_1c"]
FEATS_SOLAR = ["rpt_0.2C_discharge_capacity", "rpt_0.2C_discharge_energy", "v_02c"]


@st.cache_resource
def load_models():
    """저장된 .pkl 모델을 불러오고, 환경(sklearn 버전) 차이 시 train_85_data.csv로 자동 재학습합니다."""
    rf_peak, rf_solar = None, None
    try:
        if os.path.exists("rf_peak_1c.pkl") and os.path.exists("rf_solar_02c.pkl"):
            rf_peak = joblib.load("rf_peak_1c.pkl")
            rf_solar = joblib.load("rf_solar_02c.pkl")
            rf_peak.predict_proba(np.array([[4.0, 14.0, 3.5]]))
            rf_solar.predict_proba(np.array([[4.2, 15.0, 3.6]]))
            return rf_peak, rf_solar, "pkl"
    except Exception:
        pass

    train_df = pd.read_csv("train_85_data.csv")
    rf_peak = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_peak.fit(train_df[FEATS_PEAK], train_df["y_Peak"])

    rf_solar = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_solar.fit(train_df[FEATS_SOLAR], train_df["y_Solar"])
    return rf_peak, rf_solar, "csv_fallback"


@st.cache_data
def load_samples():
    if os.path.exists("ext_104_samples.csv"):
        return pd.read_csv("ext_104_samples.csv")
    return pd.DataFrame()


def get_supabase_client():
    if not SUPABASE_AVAILABLE:
        return None
    try:
        url = st.secrets.get("SUPABASE_URL", "")
        key = st.secrets.get("SUPABASE_KEY", "")
        if url and key:
            return create_client(url, key)
    except Exception:
        pass
    return None


rf_peak, rf_solar, model_source = load_models()
samples_df = load_samples()
sb_client = get_supabase_client()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("🔋 21700 NCA 재사용 배터리 목적별 등급 선별 시스템")
st.caption(
    "목적별 3축 평가 인덱스(에너지·고전류·방전저항) 기준 학습 | 단일 방전(1C / 0.2C) 기반 Random Forest 예측 | "
    "MATR 학습 85셀 / 외부 검증 104셀"
)

# ---------------------------------------------------------
# Sidebar: Purpose & Input Controls
# ---------------------------------------------------------
with st.sidebar:
    st.header("1. 운용 목적 및 입력 설정")
    purpose = st.radio(
        "ESS 운용 시나리오 선택",
        ["피크저감 (1C 단독 방전)", "태양광 시간 이동 (0.2C 단독 방전)"],
        index=0,
    )
    is_peak = purpose.startswith("피크저감")

    st.divider()
    input_mode = st.radio("데이터 입력 방식", ["외부 검증 104셀 샘플 불러오기", "현장 측정값 직접 입력"])

    selected_row = None
    if input_mode == "외부 검증 104셀 샘플 불러오기" and not samples_df.empty:
        grade_col = "y_Peak" if is_peak else "y_Solar"
        options = [
            f"셀 {r['cell']} (진단 #{int(r['diag_pos'])} | 3축 기준: {GRADE_LABELS[int(r[grade_col])]})"
            for _, r in samples_df.iterrows()
        ]
        sel_idx = st.selectbox("미학습 외부 검증 셀 선택", range(len(options)), format_func=lambda i: options[i])
        selected_row = samples_df.iloc[sel_idx]
        default_cell_id = str(selected_row["cell"])
        if is_peak:
            default_q = float(selected_row["rpt_1C_discharge_capacity"])
            default_e = float(selected_row["rpt_1C_discharge_energy"])
        else:
            default_q = float(selected_row["rpt_0.2C_discharge_capacity"])
            default_e = float(selected_row["rpt_0.2C_discharge_energy"])
    else:
        default_cell_id = "TEST-CELL-001"
        default_q = 4.20 if is_peak else 4.45
        default_e = 14.90 if is_peak else 16.10

    st.subheader("2. 단일 방전 측정값")
    cell_id = st.text_input("배터리 셀 ID", value=default_cell_id)
    crate_label = "1C" if is_peak else "0.2C"
    q_val = st.number_input(
        f"{crate_label} 방전용량 Q (Ah)",
        min_value=0.10,
        max_value=6.00,
        value=round(default_q, 4),
        step=0.05,
        format="%.4f",
    )
    e_val = st.number_input(
        f"{crate_label} 방전에너지 E (Wh)",
        min_value=0.10,
        max_value=25.00,
        value=round(default_e, 4),
        step=0.10,
        format="%.4f",
    )
    v_avg = e_val / q_val if q_val > 0 else 0.0
    st.metric(f"{crate_label} 평균전압 V_avg = E / Q", f"{v_avg:.4f} V")

    st.divider()
    if sb_client is not None:
        st.success("Supabase DB 연결됨")
    else:
        st.info("Supabase 미연결 (로컬 시연 모드)")

# ---------------------------------------------------------
# Inference
# ---------------------------------------------------------
if is_peak:
    model = rf_peak
    feat_cols = FEATS_PEAK
    weights_txt = "에너지 0.25 · 고전류 0.35 · 방전저항 0.40"
    cutoffs_txt = "하 < 83.68점 | 중 83.68~101.80점 | 상 ≥ 101.80점"
    ext_acc_txt, ext_auc_txt = "94.42%", "0.9943"
else:
    model = rf_solar
    feat_cols = FEATS_SOLAR
    weights_txt = "에너지 0.60 · 고전류 0.15 · 방전저항 0.25"
    cutoffs_txt = "하 < 89.64점 | 중 89.64~107.03점 | 상 ≥ 107.03점"
    ext_acc_txt, ext_auc_txt = "94.57%", "0.9925"

X_in = pd.DataFrame([[q_val, e_val, v_avg]], columns=feat_cols)
probs = model.predict_proba(X_in)[0]
pred_class = int(np.argmax(probs))
confidence = float(np.max(probs))
is_boundary = (confidence < 0.75) or (pred_class == 1)

# ---------------------------------------------------------
# Main Dashboard: Top KPI Cards
# ---------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div style="padding:14px 16px; border-radius:10px; background:{GRADE_COLORS[pred_class]}18; border-left:6px solid {GRADE_COLORS[pred_class]};">
            <div style="font-size:13px; color:#555;">최종 예측 등급 ({crate_label} RF)</div>
            <div style="font-size:28px; font-weight:800; color:{GRADE_COLORS[pred_class]};">{GRADE_LABELS[pred_class]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.metric("예측 신뢰도 (최대 확률)", f"{confidence*100:.1f}%")
with c3:
    st.metric("모델 외부 검증 성능 (104셀)", f"{ext_acc_txt}", f"Macro-AUC {ext_auc_txt}")
with c4:
    if selected_row is not None:
        true_col = "y_Peak" if is_peak else "y_Solar"
        idx_col = "Index_Peak" if is_peak else "Index_Solar"
        true_grade = int(selected_row[true_col])
        true_idx = float(selected_row[idx_col])
        match_txt = "일치" if true_grade == pred_class else "경계 차이"
        st.metric("실제 3축 기준 등급 (검증용)", GRADE_LABELS[true_grade], f"{true_idx:.1f}점 ({match_txt})")
    else:
        rec_label = "추가 정밀진단 권장" if is_boundary else PRIORITY_LABELS[pred_class]
        st.metric("선별 권고 구분", rec_label, "상대 성능 평가 기준")

# 등급별 판정 가이드 배너
if is_boundary:
    st.warning(
        f"⚠️ **판정 가이드:** {GRADE_DESC[pred_class]} "
        f"(예측 신뢰도 {confidence*100:.1f}% — 등급 경계 구간이므로 추가 방전저항 정밀진단을 권장합니다.)"
    )
elif pred_class == 2:
    st.success(f"✅ **판정 가이드:** {GRADE_DESC[pred_class]}")
else:
    st.error(f"🔻 **판정 가이드:** {GRADE_DESC[pred_class]}")

# 전 등급 공통 안전성 점검 안내
st.info(f"ℹ️ **공통 안내:** {COMMON_SAFETY_NOTICE}")

# ---------------------------------------------------------
# Middle Section: Probability Chart & Reference Spec
# ---------------------------------------------------------
left_col, right_col = st.columns([1.25, 1.0])

with left_col:
    st.subheader("📊 등급별 예측 확률 분포 (Random Forest)")
    prob_df = pd.DataFrame({
        "등급": ["하 (Low)", "중 (Mid)", "상 (High)"],
        "예측 확률 (%)": [round(probs[0] * 100, 2), round(probs[1] * 100, 2), round(probs[2] * 100, 2)],
    }).set_index("등급")
    st.bar_chart(prob_df, height=260)

with right_col:
    st.subheader("📋 적용된 3축 인덱스 기준 요약")
    st.markdown(
        f"""
- **선택 시나리오:** {purpose}
- **3축 가중치 기준:** {weights_txt}
- **학습군 3분위 등급 경계:** {cutoffs_txt}
- **입력 변수 (3개):** {crate_label} 용량 `{q_val:.4f} Ah`, 에너지 `{e_val:.4f} Wh`, 평균전압 `{v_avg:.4f} V`
- **분류 신뢰성 검증 (외부 104셀):** `상 ↔ 하` 극단 오분류 **0건 (0.0%)**
        """
    )

    if st.button("💾 현재 판정 결과 Supabase DB 저장", type="primary", use_container_width=True):
        record = {
            "cell_id": cell_id,
            "purpose": "peak_shaving" if is_peak else "solar_shifting",
            "c_rate": crate_label,
            "discharge_capacity": round(q_val, 4),
            "discharge_energy": round(e_val, 4),
            "avg_voltage": round(v_avg, 4),
            "predicted_grade": GRADE_LABELS[pred_class],
            "prob_low": round(float(probs[0]), 4),
            "prob_mid": round(float(probs[1]), 4),
            "prob_high": round(float(probs[2]), 4),
            "boundary_alert": bool(is_boundary),
        }
        if sb_client is not None:
            try:
                sb_client.table("battery_screening_logs").insert(record).execute()
                st.success(f"셀 `{cell_id}` 진단 결과가 Supabase에 저장되었습니다.")
            except Exception as e:
                st.error(f"DB 저장 실패: {e}")
        else:
            if "local_logs" not in st.session_state:
                st.session_state["local_logs"] = []
            record["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state["local_logs"].insert(0, record)
            st.info("Supabase Secrets 미설정 상태이므로 임시 세션 이력에 저장되었습니다.")

# ---------------------------------------------------------
# Bottom Section: Screening History Log (Supabase / Local)
# ---------------------------------------------------------
st.divider()
st.subheader("🗂️ 최근 배터리 선별 이력 (Supabase DB 연동)")

DISPLAY_COLS = [
    "created_at",
    "cell_id",
    "purpose",
    "c_rate",
    "discharge_capacity",
    "discharge_energy",
    "avg_voltage",
    "predicted_grade",
    "prob_low",
    "prob_mid",
    "prob_high",
    "boundary_alert",
]

if sb_client is not None:
    try:
        res = sb_client.table("battery_screening_logs").select("*").order("created_at", desc=True).limit(15).execute()
        if res.data:
            log_df = pd.DataFrame(res.data)
            show_cols = [c for c in DISPLAY_COLS if c in log_df.columns]
            st.dataframe(log_df[show_cols], use_container_width=True, hide_index=True)
        else:
            st.caption("아직 저장된 진단 이력이 없습니다. 위 버튼을 눌러 첫 이력을 저장해 보세요.")
    except Exception as e:
        st.warning(f"이력 조회 오류 (테이블 생성 여부를 확인하세요): {e}")
else:
    if st.session_state.get("local_logs"):
        local_df = pd.DataFrame(st.session_state["local_logs"])
        show_cols = [c for c in DISPLAY_COLS if c in local_df.columns]
        st.dataframe(local_df[show_cols], use_container_width=True, hide_index=True)
    else:
        st.caption("Supabase Secrets를 연결하면 DB에 영구 저장되며, 현재는 상단 저장 버튼을 눌러 임시 이력을 확인할 수 있습니다.")
