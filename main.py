import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ตั้งค่าหน้าเว็บ
st.set_page_config(page_title="Sales Forecasting & Anomaly Detection", layout="wide")

# Custom CSS for Deep Blue Theme
st.markdown("""
    <style>
    /* Main Background with Gradient */
    .stApp {
        background: linear-gradient(180deg, #021019 0%, #052035 100%);
        color: #ffffff;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #020a10;
        border-right: 1px solid #1e3a56;
    }
    
    /* Inputs (Selectbox, Text Input) */
    .stSelectbox > div > div {
        background-color: #0e2a42 !important;
        color: white !important;
        border: 1px solid #4DB8FF;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #0077B6;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #0096C7;
        box-shadow: 0 0 10px rgba(0, 119, 182, 0.5);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #7FDBFF !important; /* Neon Blue */
        font-family: 'Segoe UI', sans-serif;
        text-shadow: 0 0 10px rgba(127, 219, 255, 0.3);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #4DB8FF !important;
    }
    [data-testid="stMetricLabel"] {
        color: #A0AAB5 !important;
    }
    
    /* Dataframe/Tables */
    [data-testid="stDataFrame"] {
        background-color: rgba(14, 42, 66, 0.5);
        border-radius: 10px;
        padding: 10px;
    }
    
    /* Text */
    p, label, .stMarkdown {
        color: #E0E0E0 !important;
    }
    </style>
""", unsafe_allow_html=True)

# หัวข้อหลัก
st.title("📊 Sales Forecasting & Anomaly Detection System")

# แถบด้านข้างสำหรับอัปโหลดไฟล์
st.sidebar.header("Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file (e.g., data_user.csv)", type=["csv"])

# โหลดโมเดลและ Scaler (Cache ไว้เพื่อความเร็ว)
@st.cache_resource
def load_resources():
    try:
        lstm_model = tf.keras.models.load_model('lstm_sales_forecaster.h5', compile=False)
        autoencoder_model = tf.keras.models.load_model('autoencoder_anomaly_detector.h5', compile=False)
        scaler = joblib.load('scaler.pkl')
        return lstm_model, autoencoder_model, scaler
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None, None

lstm_model, autoencoder_model, scaler = load_resources()

# ฟังก์ชันช่วยทำงาน
def preprocess_data(df):
    # แปลงคอลัมน์ Date เป็น datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # เรียงข้อมูลตาม Store, Dept, Date
    df = df.sort_values(by=['Store', 'Dept', 'Date']).reset_index(drop=True)
    
    # จัดการค่าสูญหาย (เหมือนใน Train.ipynb)
    df['MarkDown1'] = df['MarkDown1'].fillna(0)
    df['MarkDown2'] = df['MarkDown2'].fillna(0)
    df['MarkDown3'] = df['MarkDown3'].fillna(0)
    df['MarkDown4'] = df['MarkDown4'].fillna(0)
    df['MarkDown5'] = df['MarkDown5'].fillna(0)
    df['CPI'] = df['CPI'].fillna(df['CPI'].mean())
    df['Unemployment'] = df['Unemployment'].fillna(df['Unemployment'].mean())
    df['IsHoliday'] = df['IsHoliday'].astype(int)
    
    # แปลงค่า Type เป็นตัวเลข (A=0, B=1, C=2) เพื่อให้ตรงกับตอนเทรน
    if df['Type'].dtype == 'object':
        df['Type'] = pd.Categorical(df['Type'], categories=['A', 'B', 'C']).codes
        
    return df

def create_sequences(data, time_steps):
    X_seq, Y_seq = [], []
    target_index = 0 # Weekly_Sales is at index 0
    for i in range(len(data) - time_steps):
        X_seq.append(data[i:(i + time_steps)])
        Y_seq.append(data[i + time_steps, target_index])
    return np.array(X_seq), np.array(Y_seq)

def create_ae_sequences(data, time_steps):
    X_seq = []
    for i in range(len(data) - time_steps + 1):
        X_seq.append(data[i:(i + time_steps)])
    return np.array(X_seq)

# ส่วนหลักของแอปพลิเคชัน
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        
        # --- แดชบอร์ด ---
        st.header("1. Dashboard 📈")
        
        # ตัวกรองข้อมูล
        stores = df['Store'].unique()
        selected_store = st.selectbox("Select Store", stores)
        
        filtered_df = df[df['Store'] == selected_store]
        
        depts = filtered_df['Dept'].unique()
        selected_dept = st.selectbox("Select Dept", depts)
        
        filtered_df = filtered_df[filtered_df['Dept'] == selected_dept]
        
        # การแสดงผลกราฟ
        st.subheader(f"Sales Data for Store {selected_store}, Dept {selected_dept}")
        st.dataframe(filtered_df.head())
        
        fig = px.line(filtered_df, x='Date', y='Weekly_Sales', title='Historical Weekly Sales', template='plotly_dark')
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', 
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#FFFFFF'),
            title_font=dict(size=20, color='#7FDBFF'),
            xaxis=dict(showgrid=True, gridcolor='#1e3a56'),
            yaxis=dict(showgrid=True, gridcolor='#1e3a56')
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # --- Preprocessing for Models ---
        # We need to process the WHOLE dataset to generate lags correctly, then filter or use specific parts
        # But for the prototype, let's process the filtered data (Store/Dept specific) as LSTM usually works on specific time series
        # However, scaler was fitted on global data. We must use the same scaler.
        
        # --- การเตรียมข้อมูลสำหรับโมเดล ---
        # ต้องประมวลผลข้อมูลทั้งหมดเพื่อสร้าง Lag Features อย่างถูกต้อง
        df_processed = preprocess_data(df.copy())
        
        # สร้างฟีเจอร์ Lag (ยอดขายย้อนหลัง 52 สัปดาห์)
        df_processed['Sales_Lag_52'] = df_processed.groupby(['Store', 'Dept'])['Weekly_Sales'].shift(52)
        
        # กรองข้อมูลเฉพาะ Store/Dept ที่เลือก
        df_model_input = df_processed[
            (df_processed['Store'] == selected_store) & 
            (df_processed['Dept'] == selected_dept)
        ].dropna(subset=['Sales_Lag_52']).reset_index(drop=True)
        
        if df_model_input.empty:
            st.warning("Not enough data to generate Lag-52 features for this Store/Dept. Need at least 52 weeks of history.")
        else:
            # คอลัมน์ที่ Scaler ต้องการ (ไม่รวม Sales_Lag_52)
            # ซึ่งตรงกับฟีเจอร์ของ Autoencoder
            scaler_cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'Size', 
                           'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5', 
                           'CPI', 'Unemployment', 'IsHoliday', 'Type']
            
            # คอลัมน์ที่ LSTM ต้องการ (รวม Sales_Lag_52 ไว้ที่ index 1)
            lstm_cols = ['Weekly_Sales', 'Sales_Lag_52', 'Temperature', 'Fuel_Price', 'Size', 
                         'MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5', 
                         'CPI', 'Unemployment', 'IsHoliday', 'Type']

            # 1. ปรับสเกลข้อมูลพื้นฐานโดยใช้ Scaler ที่โหลดมา
            data_to_scale = df_model_input[scaler_cols]
            try:
                scaled_base = scaler.transform(data_to_scale)
            except ValueError as e:
                # Fallback if feature names cause issues (e.g. order mismatch or extra cols)
                # Try passing as numpy array if names don't match exactly but dimensions do
                st.warning(f"Scaler warning: {e}. Attempting to scale by value...")
                scaled_base = scaler.transform(data_to_scale.values)

            # 2. ปรับสเกล Sales_Lag_52 ด้วยค่าสถิติของ Weekly_Sales (Index 0)
            # สูตร: X_scaled = X * scale_ + min_
            weekly_sales_scale = scaler.scale_[0]
            weekly_sales_min = scaler.min_[0]
            
            raw_lag = df_model_input['Sales_Lag_52'].values
            scaled_lag = raw_lag * weekly_sales_scale + weekly_sales_min
            
            # 3. สร้าง Input สำหรับ LSTM (14 ฟีเจอร์)
            # Insert scaled_lag at index 1
            # scaled_base structure: [Weekly_Sales, Temp, Fuel, ...]
            # We want: [Weekly_Sales, Lag52, Temp, Fuel, ...]
            
            # Split scaled_base
            col_0 = scaled_base[:, 0:1] # Weekly_Sales
            col_rest = scaled_base[:, 1:] # Temp onwards
            
            # Reshape lag for concatenation
            scaled_lag = scaled_lag.reshape(-1, 1)
            
            # Concatenate: 0 + Lag + Rest
            scaled_data_lstm = np.hstack([col_0, scaled_lag, col_rest])
            
            # --- การพยากรณ์ (Forecast) ---
            st.header("2. Forecast (LSTM) 🔮")
            if st.button("Run Forecast"):
                with st.spinner("Forecasting..."):
                    TIME_STEPS = 52
                    
                    # --- 1. การพยากรณ์ย้อนหลัง (เพื่อตรวจสอบความแม่นยำ) ---
                    if len(scaled_data_lstm) > TIME_STEPS:
                        X_lstm, Y_lstm = create_sequences(scaled_data_lstm, TIME_STEPS)
                        
                        # ทำนายผล
                        Y_pred_scaled = lstm_model.predict(X_lstm)
                        
                        # แปลงค่ากลับเป็นยอดขายจริง
                        Y_pred = (Y_pred_scaled[:, 0] - weekly_sales_min) / weekly_sales_scale
                        Y_actual = (Y_lstm - weekly_sales_min) / weekly_sales_scale
                        
                        # คำนวณค่าความคลาดเคลื่อน
                        mae = mean_absolute_error(Y_actual, Y_pred)
                        rmse = np.sqrt(mean_squared_error(Y_actual, Y_pred))
                        
                        st.metric("Historical MAE", f"{mae:,.2f}")
                        st.metric("Historical RMSE", f"{rmse:,.2f}")
                        
                        # พล็อตกราฟย้อนหลัง
                        dates = df_model_input['Date'].iloc[TIME_STEPS:].values
                        
                        forecast_df = pd.DataFrame({
                            'Date': dates,
                            'Actual': Y_actual,
                            'Forecast': Y_pred
                        })
                        
                        fig_forecast = go.Figure()
                        fig_forecast.update_layout(
                            template='plotly_dark', 
                            paper_bgcolor='rgba(0,0,0,0)', 
                            plot_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='#FFFFFF'),
                            title_font=dict(size=20, color='#7FDBFF'),
                            xaxis=dict(showgrid=True, gridcolor='#1e3a56'),
                            yaxis=dict(showgrid=True, gridcolor='#1e3a56'),
                            legend=dict(font=dict(color='#FFFFFF'))
                        )
                        fig_forecast.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Actual'], name='Actual', line=dict(color='blue')))
                        fig_forecast.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast'], name='Historical Forecast', line=dict(color='orange')))
                        
                        # --- 2. การพยากรณ์อนาคต (3 เดือนข้างหน้า) ---
                        st.subheader("Future Forecast (Next 3 Months)")
                        
                        # ขยายข้อมูลไปข้างหน้า 12 สัปดาห์ (ประมาณ 3 เดือน) โดยใช้ข้อมูลจากปีก่อนหน้า (Seasonality)
                        # เราจะยืมฟีเจอร์ Exogenous จาก 52 สัปดาห์ที่แล้ว
                        last_date = df_model_input['Date'].iloc[-1]
                        future_rows = []
                        
                        for i in range(1, 13): # 12 weeks (approx 3 months)
                            future_date = last_date + pd.Timedelta(weeks=i)
                            # Find index 52 weeks ago
                            # Since df_model_input is sorted and contiguous (mostly), we can try iloc[-52]
                            # But safer to find by date if possible, or just assume -52 index
                            # Given we dropped NaNs, the index might not align perfectly with weeks if there are missing weeks.
                            # But for this prototype, assuming -52 index is the same week last year is the best heuristic.
                            
                            ref_idx = -52 + (i - 1) # -52, -51, -50, -49
                            if abs(ref_idx) > len(df_model_input):
                                st.error("Not enough history to project future features.")
                                break
                                
                            ref_row = df_model_input.iloc[ref_idx]
                            
                            new_row = ref_row.copy()
                            new_row['Date'] = future_date
                            new_row['Weekly_Sales'] = 0 # Placeholder, will be predicted
                            # Sales_Lag_52 for T+1 is Sales at T-51. 
                            # ref_row['Weekly_Sales'] IS the sales from 52 weeks ago (approx).
                            new_row['Sales_Lag_52'] = ref_row['Weekly_Sales'] 
                            
                            future_rows.append(new_row)
                            
                        if future_rows:
                            df_future = pd.DataFrame(future_rows)
                            df_extended = pd.concat([df_model_input, df_future], ignore_index=True)
                            
                            # ปรับสเกลข้อมูลที่ขยายเพิ่ม
                            # 1. ปรับสเกลข้อมูลพื้นฐาน
                            data_to_scale_ext = df_extended[scaler_cols]
                            try:
                                scaled_base_ext = scaler.transform(data_to_scale_ext)
                            except:
                                scaled_base_ext = scaler.transform(data_to_scale_ext.values)
                                
                            # 2. ปรับสเกล Manual Lag
                            raw_lag_ext = df_extended['Sales_Lag_52'].values
                            scaled_lag_ext = raw_lag_ext * weekly_sales_scale + weekly_sales_min
                            
                            # 3. สร้าง Input สำหรับ LSTM
                            col_0_ext = scaled_base_ext[:, 0:1]
                            col_rest_ext = scaled_base_ext[:, 1:]
                            scaled_lag_ext = scaled_lag_ext.reshape(-1, 1)
                            scaled_data_lstm_ext = np.hstack([col_0_ext, scaled_lag_ext, col_rest_ext])
                            
                            # ลูปการทำนายแบบ Autoregressive (ใช้ผลทำนายเป็น Input ของรอบถัดไป)
                            future_preds = []
                            current_history_len = len(df_model_input)
                            
                            for i in range(12):
                                # Sequence: [End of History + i - 52  :  End of History + i]
                                # Index of row to predict: current_history_len + i
                                # Input slice: [current_history_len + i - 52 : current_history_len + i]
                                
                                seq_start = current_history_len + i - TIME_STEPS
                                seq_end = current_history_len + i
                                
                                input_seq = scaled_data_lstm_ext[seq_start:seq_end]
                                input_seq = input_seq.reshape(1, TIME_STEPS, 14)
                                
                                # Predict
                                pred_scaled = lstm_model.predict(input_seq)
                                pred_val_scaled = pred_scaled[0, 0]
                                
                                # Update the extended array with this prediction for the next step's input
                                # The 'Weekly_Sales' column is at index 0
                                scaled_data_lstm_ext[current_history_len + i, 0] = pred_val_scaled
                                
                                # แปลงค่ากลับ
                                pred_val = (pred_val_scaled - weekly_sales_min) / weekly_sales_scale
                                future_preds.append(pred_val)
                            
                            # เพิ่มผลทำนายลงในกราฟ
                            future_dates = df_future['Date']
                            fig_forecast.add_trace(go.Scatter(x=future_dates, y=future_preds, name='Future Forecast', line=dict(color='green', dash='dash')))
                            
                            fig_forecast.update_layout(title="Actual vs Forecast Sales (with Future Prediction)")
                            st.plotly_chart(fig_forecast, use_container_width=True)
                            
                            # แสดงตารางผลลัพธ์
                            future_df_display = pd.DataFrame({'Date': future_dates, 'Predicted Sales': future_preds})
                            st.dataframe(future_df_display)

                    else:
                        st.error(f"Not enough data for LSTM sequences. Need > {TIME_STEPS} rows after lag generation.")

            # --- การตรวจจับความผิดปกติ (Anomaly Detection) ---
            st.header("3. Anomaly Detection (Autoencoder) 🚨")
            if st.button("Detect Anomalies"):
                with st.spinner("Detecting Anomalies..."):
                    AE_TIME_STEPS = 7
                    
                    # ใช้ข้อมูล scaled_base โดยตรง (13 ฟีเจอร์ ตามที่ Autoencoder เทรนมา)
                    X_ae = create_ae_sequences(scaled_base, AE_TIME_STEPS)
                    
                    # ทำนาย (สร้างภาพใหม่)
                    X_pred_ae = autoencoder_model.predict(X_ae)
                    
                    # คำนวณ Error (MAE ของแต่ละจุดข้อมูล)
                    reconstruction_error = np.abs(X_ae[:, :, 0] - X_pred_ae[:, :, 0]).mean(axis=1)
                    
                    # กำหนดเกณฑ์ (Threshold) ที่เปอร์เซ็นไทล์ที่ 95
                    threshold = np.percentile(reconstruction_error, 95)
                    
                    anomalies = reconstruction_error > threshold
                    
                    # แสดงผล
                    st.write(f"Anomaly Threshold: {threshold:.4f}")
                    st.write(f"Found {np.sum(anomalies)} anomalies out of {len(anomalies)} data points.")
                    
                    # พล็อตกราฟจุดผิดปกติ
                    dates_ae = df_model_input['Date'].iloc[AE_TIME_STEPS-1:].values
                    
                    # Ensure lengths match
                    if len(dates_ae) > len(reconstruction_error):
                        dates_ae = dates_ae[:len(reconstruction_error)]
                    
                    anomaly_df = pd.DataFrame({
                        'Date': dates_ae,
                        'Error': reconstruction_error,
                        'IsAnomaly': anomalies,
                        'Sales': df_model_input['Weekly_Sales'].iloc[AE_TIME_STEPS-1:].values
                    })
                    
                    fig_ae = px.scatter(anomaly_df, x='Date', y='Sales', color='IsAnomaly', 
                                      color_discrete_map={False: '#00A8E8', True: '#FF4136'},
                                      title="Anomaly Detection on Sales",
                                      template='plotly_dark')
                    fig_ae.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', 
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#FFFFFF'),
                        title_font=dict(size=20, color='#7FDBFF'),
                        xaxis=dict(showgrid=True, gridcolor='#1e3a56'),
                        yaxis=dict(showgrid=True, gridcolor='#1e3a56')
                    )
                    st.plotly_chart(fig_ae, use_container_width=True)
                    
                    # แสดงตารางข้อมูลที่ผิดปกติ
                    if np.sum(anomalies) > 0:
                        st.subheader("Detected Anomalies")
                        st.dataframe(anomaly_df[anomaly_df['IsAnomaly'] == True])

    except Exception as e:
        st.error(f"Error processing file: {e}")
else:
    st.info("Please upload a CSV file to begin.")
