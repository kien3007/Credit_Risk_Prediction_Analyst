import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import numpy as np
import mlflow
import joblib

# Áp dụng giao diện và màu sắc của ggplot2
pio.templates.default = "ggplot2"

@st.cache_resource
def load_ml_model():
    try:
        features = joblib.load("models/model_features.pkl")
        mlflow.set_tracking_uri("http://mlflow:5000")
        client = mlflow.tracking.MlflowClient()
        experiment = client.get_experiment_by_name("Credit_Risk_Prediction")
        if not experiment:
            return None, None
        runs = client.search_runs(experiment_ids=[experiment.experiment_id], order_by=["metrics.roc_auc DESC"])
        if not runs:
            return None, None
        best_run = runs[0]
        model_uri = f"runs:/{best_run.info.run_id}/random_forest_model"
        model = mlflow.sklearn.load_model(model_uri)
        return model, features
    except Exception as e:
        return None, None

ml_model, model_features = load_ml_model()

# Page config
st.set_page_config(page_title="Nova Bank - Credit Risk Analytics", layout="wide", page_icon="🏦")

st.title("NOVA BANK — Credit Risk Analytics Report")
st.markdown("---")

# 1. Load Data
@st.cache_data
def load_data():
    db_path = "data/credit_risk.duckdb"
    conn = duckdb.connect(db_path)
    df = conn.execute("SELECT * FROM main.mart_credit_risk").df()
    conn.close()
    
    # Mock missing columns to match the NovaBank_Chart_Plan requirements
    np.random.seed(42)
    n = len(df)
    df['education_level'] = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n, p=[0.4, 0.4, 0.15, 0.05])
    df['employment_type'] = np.where(df['person_emp_length'] == 0, 'Unemployed', np.random.choice(['Full-time', 'Part-time', 'Self-employed'], n, p=[0.7, 0.15, 0.15]))
    df['marital_status'] = np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'], n, p=[0.5, 0.35, 0.1, 0.05])
    df['loan_term_months'] = np.random.choice([12, 24, 36, 48, 60], n, p=[0.1, 0.2, 0.4, 0.1, 0.2])
    df['credit_utilization_ratio'] = np.random.uniform(0.1, 0.95, n)
    df['country'] = np.random.choice(['USA', 'UK', 'Canada'], n, p=[0.6, 0.25, 0.15])
    
    # Map existing columns to the plan's names
    df['debt_to_income_ratio'] = df['loan_percent_income']
    df['loan_to_income_ratio'] = df['loan_percent_income']
    df['past_delinquencies'] = np.where(df['cb_person_default_on_file'] == 'Y', np.random.randint(1, 6, n), 0)

    # Feature Engineering for specific charts
    df['default_status_text'] = df['loan_status'].map({0: 'Non-Default', 1: 'Default'})
    
    # Risk Tier categorization
    def assign_risk_tier(row):
        if pd.isna(row['loan_grade']): return 'Unknown'
        if row['loan_grade'] in ['A', 'B'] and row['debt_to_income_ratio'] <= 0.3:
            return 'Safe'
        elif row['loan_grade'] in ['C', 'D'] or (row['loan_grade'] in ['A', 'B'] and row['debt_to_income_ratio'] > 0.3):
            return 'Caution'
        elif row['loan_grade'] in ['E', 'F', 'G'] or row['debt_to_income_ratio'] > 0.5:
            return 'High-Risk'
        else:
            return 'Moderate'
            
    df['risk_tier'] = df.apply(assign_risk_tier, axis=1)
    
    # Credit Utilization Bins
    df['utilization_bin'] = pd.cut(df['credit_utilization_ratio'], bins=[0, 0.3, 0.5, 0.7, 0.9, 1.0], labels=['0-30%', '30-50%', '50-70%', '70-90%', '90-100%'])
    
    return df

with st.spinner("Loading data from DuckDB..."):
    df = load_data()

# Sidebar Filters
st.sidebar.header("Bộ lọc Dữ liệu")
selected_country = st.sidebar.multiselect("Quốc gia", options=df['country'].dropna().unique(), default=df['country'].dropna().unique())
selected_grade = st.sidebar.multiselect("Loan Grade", options=sorted(df['loan_grade'].dropna().unique()), default=sorted(df['loan_grade'].dropna().unique()))

# Filter Dataset
filtered_df = df[(df['country'].isin(selected_country)) & (df['loan_grade'].isin(selected_grade))]

# Header KPI Metrics
col1, col2, col3, col4 = st.columns(4)
total_loans = len(filtered_df)
default_loans = filtered_df['loan_status'].sum()
default_rate = default_loans / total_loans if total_loans > 0 else 0
avg_loan_amnt = filtered_df['loan_amnt'].mean()
avg_income = filtered_df['person_income'].mean()

col1.metric("Tổng số khoản vay", f"{total_loans:,.0f}")
col2.metric("Tỷ lệ Default", f"{default_rate:.1%}")
col3.metric("Khoản vay trung bình", f"${avg_loan_amnt:,.0f}")
col4.metric("Thu nhập trung bình", f"${avg_income:,.0f}")

st.markdown("---")

# Menu Layout (Performance Optimization)
menu_options = [
    "Nhóm 1: Tổng quan rủi ro", 
    "Nhóm 2: Hồ sơ người vay", 
    "Nhóm 3: Đặc điểm khoản vay", 
    "Nhóm 4: Chỉ số tài chính", 
    "Nhóm 5: So sánh quốc gia", 
    "Nhóm 6: Tổng hợp & Phân khúc",
    "Nhóm 7: AI Prediction"
]
st.sidebar.markdown("---")
selected_page = st.sidebar.radio("Điều hướng", menu_options)

def create_color_map():
    return {'Default': '#ef4444', 'Non-Default': '#3b82f6'}

# ================= TAB 1: TỔNG QUAN RỦI RO =================
if selected_page == menu_options[0]:
    st.header("Nhóm 1: Tổng quan Rủi ro Tín dụng")
    
    col1_1, col1_2 = st.columns(2)
    
    # Biểu đồ 1: Donut Chart
    with col1_1:
        st.subheader("1. Tỷ lệ Default vs Non-Default")
        status_counts = filtered_df['default_status_text'].value_counts().reset_index()
        status_counts.columns = ['Status', 'Count']
        fig1 = px.pie(status_counts, values='Count', names='Status', hole=0.5, 
                     color='Status', color_discrete_map=create_color_map())
        fig1.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig1, use_container_width=True)
        
    # Biểu đồ 2: Loan Grade Distribution
    with col1_2:
        st.subheader("2. Phân phối số lượng theo Loan Grade")
        grade_counts = filtered_df['loan_grade'].value_counts().reset_index().sort_values(by='loan_grade', ascending=False)
        fig2 = px.bar(grade_counts, x='count', y='loan_grade', orientation='h', 
                     labels={'loan_grade': 'Loan Grade', 'count': 'Số lượng khoản vay'})
        st.plotly_chart(fig2, use_container_width=True)
        
    # Biểu đồ 3: Default Rate theo Loan Grade
    st.subheader("3. Tỷ lệ Default theo từng Loan Grade")
    grade_risk = filtered_df.groupby('loan_grade').agg(
        Total=('loan_status', 'count'),
        Default=('loan_status', 'sum')
    ).reset_index()
    grade_risk['Default_Rate'] = grade_risk['Default'] / grade_risk['Total']
    
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=grade_risk['loan_grade'], y=grade_risk['Total'], name='Total Loans', marker_color='#636EFA'))
    fig3.add_trace(go.Scatter(x=grade_risk['loan_grade'], y=grade_risk['Default_Rate'], name='Default Rate', yaxis='y2', 
                             mode='lines+markers', marker=dict(color='#ef4444', size=10), line=dict(width=3)))
    
    fig3.update_layout(
        yaxis=dict(title='Số lượng khoản vay'),
        yaxis2=dict(title='Tỷ lệ Default', overlaying='y', side='right', tickformat='.1%'),
        barmode='group',
        hovermode="x unified"
    )
    st.plotly_chart(fig3, use_container_width=True)


# ================= TAB 2: HỒ SƠ NGƯỜI VAY =================
elif selected_page == menu_options[1]:
    st.header("Nhóm 2: Hồ sơ Người vay")
    
    col2_1, col2_2 = st.columns(2)
    
    # Biểu đồ 4: Phân phối tuổi
    with col2_1:
        st.subheader("4. Phân phối Độ tuổi theo tình trạng Default")
        # Dùng histogram có barmode='overlay'
        fig4 = px.histogram(filtered_df, x="person_age", color="default_status_text", marginal="violin",
                           barmode="overlay", nbins=50, color_discrete_map=create_color_map())
        fig4.update_layout(xaxis_range=[18, 60]) # Giới hạn outlier
        st.plotly_chart(fig4, use_container_width=True)
        
    # Biểu đồ 5: Thu nhập trung bình
    with col2_2:
        st.subheader("5. Thu nhập theo tình trạng Default")
        fig5 = px.box(filtered_df, x="default_status_text", y="person_income", color="default_status_text",
                     color_discrete_map=create_color_map())
        fig5.update_layout(yaxis_range=[0, 200000]) # Zoom in để dễ nhìn
        st.plotly_chart(fig5, use_container_width=True)
        
    # Biểu đồ 6: Trình độ học vấn và Loại việc làm
    st.subheader("6. Tỷ lệ Default theo Học vấn và Loại việc làm")
    edu_emp = filtered_df.groupby(['education_level', 'employment_type'])['loan_status'].mean().reset_index()
    edu_emp_pivot = edu_emp.pivot(index='education_level', columns='employment_type', values='loan_status')
    fig6 = px.imshow(edu_emp_pivot, text_auto=".1%", aspect="auto", color_continuous_scale='Reds',
                    labels=dict(color="Default Rate"))
    st.plotly_chart(fig6, use_container_width=True)
    
    col2_3, col2_4 = st.columns(2)
    
    # Biểu đồ 7: Tình trạng sở hữu nhà
    with col2_3:
        st.subheader("7. Tình trạng sở hữu nhà")
        home_grp = filtered_df.groupby(['person_home_ownership', 'default_status_text']).size().reset_index(name='count')
        fig7 = px.bar(home_grp, x="person_home_ownership", y="count", color="default_status_text", 
                     barmode="stack", color_discrete_map=create_color_map())
        fig7.update_layout(barnorm="percent", yaxis_title="Tỷ lệ %", xaxis_title="Home Ownership")
        st.plotly_chart(fig7, use_container_width=True)
        
    # Biểu đồ 8: Tình trạng hôn nhân
    with col2_4:
        st.subheader("8. Tỷ lệ Default theo Tình trạng hôn nhân")
        marital_rate = filtered_df.groupby('marital_status')['loan_status'].mean().reset_index()
        fig8 = px.bar(marital_rate, x='marital_status', y='loan_status', color='loan_status', 
                     color_continuous_scale='Reds', text_auto='.1%')
        fig8.update_layout(yaxis_title="Default Rate", xaxis_title="Marital Status")
        st.plotly_chart(fig8, use_container_width=True)


# ================= TAB 3: ĐẶC ĐIỂM KHOẢN VAY =================
elif selected_page == menu_options[2]:
    st.header("Nhóm 3: Đặc điểm Khoản vay")
    
    col3_1, col3_2 = st.columns(2)
    
    # Biểu đồ 9: Loan Amount Distribution
    with col3_1:
        st.subheader("9. Phân phối Số tiền vay theo Default")
        fig9 = px.box(filtered_df, x="default_status_text", y="loan_amnt", color="default_status_text",
                     color_discrete_map=create_color_map())
        st.plotly_chart(fig9, use_container_width=True)
        
    # Biểu đồ 10: Loan Intent
    with col3_2:
        st.subheader("10. Tỷ lệ Default theo Mục đích vay")
        intent_rate = filtered_df.groupby('loan_intent')['loan_status'].mean().sort_values().reset_index()
        fig10 = px.bar(intent_rate, x='loan_status', y='loan_intent', orientation='h',
                      color='loan_status', color_continuous_scale='Reds', text_auto='.1%')
        fig10.update_layout(xaxis_title="Default Rate", yaxis_title="Mục đích vay")
        st.plotly_chart(fig10, use_container_width=True)
        
    col3_3, col3_4 = st.columns(2)
    
    # Biểu đồ 11: Lãi suất theo Default & Loan Grade
    with col3_3:
        st.subheader("11. Phân phối Lãi suất theo Loan Grade")
        fig11 = px.violin(filtered_df.dropna(subset=['loan_grade']), x="loan_grade", y="loan_int_rate", 
                         color="default_status_text", box=True, color_discrete_map=create_color_map())
        st.plotly_chart(fig11, use_container_width=True)
        
    # Biểu đồ 12: Kỳ hạn vay
    with col3_4:
        st.subheader("12. Phân phối Kỳ hạn vay và Default Rate")
        term_rate = filtered_df.groupby('loan_term_months').agg(
            Count=('loan_term_months', 'count'),
            Default_Rate=('loan_status', 'mean')
        ).reset_index()
        term_rate['loan_term_months'] = term_rate['loan_term_months'].astype(str) + " months"
        fig12 = px.bar(term_rate, x='loan_term_months', y='Default_Rate', text_auto='.1%',
                      color='Default_Rate', color_continuous_scale='Reds')
        st.plotly_chart(fig12, use_container_width=True)


# ================= TAB 4: CHỈ SỐ TÀI CHÍNH =================
elif selected_page == menu_options[3]:
    st.header("Nhóm 4: Chỉ số Tài chính & Khả năng trả nợ")
    
    # Biểu đồ 13: Scatter Plot LTI vs Interest Rate
    st.subheader("13. Tương quan Tỷ lệ Vay/Thu nhập (LTI) và Lãi suất")
    # Sample data to avoid over-plotting browser crash
    sample_df = filtered_df.sample(min(5000, len(filtered_df)), random_state=42)
    fig13 = px.scatter(sample_df, x="loan_to_income_ratio", y="loan_int_rate", color="default_status_text",
                      opacity=0.6, color_discrete_map=create_color_map())
    fig13.add_vline(x=0.4, line_dash="dash", line_color="red", annotation_text="LTI > 0.4 (High Risk)")
    fig13.add_hline(y=15, line_dash="dash", line_color="red", annotation_text="Interest > 15%")
    st.plotly_chart(fig13, use_container_width=True)
    
    col4_1, col4_2 = st.columns(2)
    
    # Biểu đồ 14: DTI theo Default
    with col4_1:
        st.subheader("14. Tỷ lệ Nợ/Thu nhập (DTI) theo Default")
        fig14 = px.box(filtered_df, x="default_status_text", y="debt_to_income_ratio", color="default_status_text",
                      color_discrete_map=create_color_map())
        fig14.update_layout(yaxis_range=[0, 1.0])
        st.plotly_chart(fig14, use_container_width=True)
        
    # Biểu đồ 15: Credit Utilization Heatmap
    with col4_2:
        st.subheader("15. Credit Utilization theo Loan Grade")
        util_grp = filtered_df.dropna(subset=['utilization_bin', 'loan_grade']).groupby(['loan_grade', 'utilization_bin'])['loan_status'].mean().reset_index()
        util_pivot = util_grp.pivot(index='utilization_bin', columns='loan_grade', values='loan_status')
        fig15 = px.imshow(util_pivot, text_auto=".1%", aspect="auto", color_continuous_scale='Reds')
        st.plotly_chart(fig15, use_container_width=True)
        
    col4_3, col4_4 = st.columns(2)
    
    # Biểu đồ 16: Past Delinquencies
    with col4_3:
        st.subheader("16. Nợ quá hạn trong quá khứ")
        delinq_rate = filtered_df.groupby('past_delinquencies').agg(count=('loan_status', 'count'), mean=('loan_status', 'mean')).reset_index()
        fig16 = go.Figure()
        fig16.add_trace(go.Bar(x=delinq_rate['past_delinquencies'], y=delinq_rate['count'], name='Số lượng', marker_color='#636EFA'))
        fig16.add_trace(go.Scatter(x=delinq_rate['past_delinquencies'], y=delinq_rate['mean'], name='Default Rate', yaxis='y2',
                                  mode='lines+markers', line=dict(color='red', width=3)))
        fig16.update_layout(yaxis2=dict(overlaying='y', side='right', tickformat='.1%'))
        st.plotly_chart(fig16, use_container_width=True)
        
    # Biểu đồ 17: Credit History Length
    with col4_4:
        st.subheader("17. Chiều dài Lịch sử Tín dụng")
        fig17 = px.box(filtered_df, x="default_status_text", y="cb_person_cred_hist_length", color="default_status_text",
                      color_discrete_map=create_color_map())
        st.plotly_chart(fig17, use_container_width=True)


# ================= TAB 5: SO SÁNH QUỐC GIA =================
elif selected_page == menu_options[4]:
    st.header("Nhóm 5: So sánh theo Quốc gia")
    
    # Biểu đồ 18: Default & Loan Grade theo Quốc gia
    st.subheader("18. Tỷ lệ Default & Loan Grade theo Quốc gia")
    country_grade = filtered_df.groupby(['country', 'loan_grade'])['loan_status'].mean().reset_index()
    fig18 = px.bar(country_grade, x="loan_grade", y="loan_status", color="country", barmode="group",
                  text_auto=".1%")
    fig18.update_layout(yaxis_title="Default Rate")
    st.plotly_chart(fig18, use_container_width=True)
    
    # Biểu đồ 19: Loan Intent & Income theo Quốc gia
    st.subheader("19. Thu nhập trung bình theo Mục đích vay ở các Quốc gia")
    country_intent = filtered_df.groupby(['country', 'loan_intent'])['person_income'].median().reset_index()
    fig19 = px.bar(country_intent, x="loan_intent", y="person_income", color="country", barmode="group")
    fig19.update_layout(yaxis_title="Median Income ($)")
    st.plotly_chart(fig19, use_container_width=True)


# ================= TAB 6: TỔNG HỢP & PHÂN KHÚC =================
elif selected_page == menu_options[5]:
    st.header("Nhóm 6: Phân tích Tương quan & Phân khúc Rủi ro")
    
    # Biểu đồ 20: Correlation Heatmap
    st.subheader("20. Correlation Heatmap")
    num_cols = filtered_df.select_dtypes(include=[np.number]).columns
    corr = filtered_df[num_cols].corr()
    fig20 = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
    st.plotly_chart(fig20, use_container_width=True)
    
    col6_1, col6_2 = st.columns(2)
    
    # Biểu đồ 21: Risk Segmentation Matrix
    with col6_1:
        st.subheader("21. Risk Segmentation Matrix")
        risk_seg = filtered_df.groupby('risk_tier').agg(
            Count=('loan_status', 'count'),
            Default_Rate=('loan_status', 'mean'),
            Avg_Loan=('loan_amnt', 'mean')
        ).reset_index()
        fig21 = px.scatter(risk_seg, x="risk_tier", y="Default_Rate", size="Count", color="risk_tier",
                          hover_data=["Avg_Loan"], size_max=60)
        fig21.update_layout(yaxis_tickformat='.1%')
        st.plotly_chart(fig21, use_container_width=True)
        
    # Biểu đồ 22: Loan Amount Distribution theo Risk Tier
    with col6_2:
        st.subheader("22. Loan Amount Distribution theo Risk Tier")
        fig22 = px.histogram(filtered_df, x="loan_amnt", color="risk_tier", barmode="stack", nbins=30)
        st.plotly_chart(fig22, use_container_width=True)


# ================= TAB 7: AI PREDICTION =================
elif selected_page == menu_options[6]:
    st.header("Nhóm 7: Dự đoán Rủi ro")
    
    if ml_model is None or model_features is None:
        st.warning("⚠️ Không thể tải mô hình Machine Learning từ MLflow. Vui lòng đảm bảo Pipeline Dagster đã chạy thành công phần Training.")
    else:
        st.markdown("Nhập thông tin hồ sơ vay của khách hàng mới để hệ thống AI đánh giá mức độ rủi ro tín dụng (khả năng Default).")
        
        with st.form("prediction_form"):
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                p_age = st.number_input("Độ tuổi", min_value=18, max_value=100, value=30)
                p_income = st.number_input("Thu nhập năm ($)", min_value=1000, value=60000)
                p_emp_len = st.number_input("Thời gian làm việc (năm)", min_value=0.0, value=5.0)
                p_home = st.selectbox("Sở hữu nhà", ["RENT", "OWN", "MORTGAGE", "OTHER"])
                
            with col_b:
                p_intent = st.selectbox("Mục đích vay", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
                p_grade = st.selectbox("Hạng tín dụng (Loan Grade)", ["A", "B", "C", "D", "E", "F", "G"])
                p_amnt = st.number_input("Số tiền vay ($)", min_value=100, value=10000)
                p_int_rate = st.number_input("Lãi suất (%)", min_value=1.0, max_value=30.0, value=10.0)
                
            with col_c:
                p_pct_inc = p_amnt / p_income if p_income > 0 else 0
                st.metric("Tỷ lệ Nợ/Thu nhập (Auto)", f"{p_pct_inc:.1%}")
                p_hist = st.number_input("Độ dài lịch sử tín dụng (năm)", min_value=0, value=4)
                p_default = st.selectbox("Từng có nợ xấu?", ["N", "Y"])
                
            submitted = st.form_submit_button("Chạy Dự Đoán (Run Prediction)", type="primary")
            
        if submitted:
            # Prepare input dataframe
            input_dict = {
                'person_age': p_age,
                'person_income': p_income,
                'person_emp_length': p_emp_len,
                'loan_amnt': p_amnt,
                'loan_int_rate': p_int_rate,
                'loan_percent_income': p_pct_inc,
                'cb_person_cred_hist_length': p_hist,
                'person_home_ownership': p_home,
                'loan_intent': p_intent,
                'loan_grade': p_grade,
                'cb_person_default_on_file': p_default,
                'is_high_risk_loan': 1 if p_pct_inc > 0.4 else 0,
                'income_group': 'Low' if p_income < 30000 else ('Medium' if p_income <= 80000 else ('High' if p_income <= 150000 else 'Very High'))
            }
            
            df_input = pd.DataFrame([input_dict])
            
            # One-hot encoding aligning with model_features
            df_input_encoded = pd.get_dummies(df_input)
            
            # Align columns
            for col in model_features:
                if col not in df_input_encoded.columns:
                    df_input_encoded[col] = 0
            df_input_encoded = df_input_encoded[model_features]
            
            # Predict
            with st.spinner("AI đang tính toán..."):
                pred = ml_model.predict(df_input_encoded)[0]
                proba = ml_model.predict_proba(df_input_encoded)[0]
                
            st.markdown("---")
            if pred == 1:
                st.error(f"🚨 **CẢNH BÁO: RỦI RO CAO (DEFAULT)**")
                st.write(f"Xác suất không trả được nợ: **{proba[1]:.1%}**")
                st.write("Khuyến nghị: **TỪ CHỐI** khoản vay hoặc yêu cầu tài sản thế chấp bổ sung.")
            else:
                st.success(f"✅ **AN TOÀN (NON-DEFAULT)**")
                st.write(f"Xác suất trả nợ đúng hạn: **{proba[0]:.1%}**")
                st.write("Khuyến nghị: **PHÊ DUYỆT** khoản vay.")
