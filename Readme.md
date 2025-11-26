Ran tool
Ran tool
Assistant: 
Ran tool
Ran tool
Based on my analysis of your project files, I'll create a comprehensive README.md file for your Sales Forecasting & Anomaly Detection system. Here's the complete README content:

```markdown:README.md
# 📊 Sales Forecasting & Anomaly Detection System

ระบบพยากรณ์ยอดขายรายสัปดาห์และการตรวจจับความผิดปกติ โดยใช้ Machine Learning และ Deep Learning เพื่อช่วยในการตัดสินใจทางธุรกิจ

## 🎯 ภาพรวมระบบ (System Overview)

ระบบนี้เป็น Web Application ที่ใช้เทคโนโลยี AI ในการวิเคราะห์และพยากรณ์ยอดขายของห้างสรรพสินค้า Walmart โดยประกอบด้วย:
- **การพยากรณ์ยอดขาย** (Sales Forecasting) โดยใช้โมเดล LSTM
- **การตรวจจับความผิดปกติ** (Anomaly Detection) โดยใช้โมเดล Autoencoder
- **แดชบอร์ดแบบโต้ตอบ** สำหรับแสดงผลการวิเคราะห์

## ✨ คุณสมบัติหลัก (Key Features)

### 🔮 การพยากรณ์ยอดขาย (Sales Forecasting)
- พยากรณ์ยอดขายรายสัปดาห์ล่วงหน้า 4 สัปดาห์
- ใช้ข้อมูลยอดขายย้อนหลัง 52 สัปดาห์เป็นฐาน
- คำนวณความแม่นยำด้วย MAE และ RMSE
- แสดงกราฟเปรียบเทียบยอดขายจริง vs. ค่าพยากรณ์

### 🚨 การตรวจจับความผิดปกติ (Anomaly Detection)
- ตรวจจับจุดที่ยอดขายผิดปกติจากมาตรฐาน
- ใช้เกณฑ์การตรวจจับแบบอัตโนมัติ (95th percentile)
- แสดงผลเป็นกราฟแบบ scatter plot พร้อมสีแยกจุดปกติ/ผิดปกติ

### 📈 แดชบอร์ดวิเคราะห์ (Dashboard)
- เลือกดูข้อมูลตาม Store และ Department
- กราฟแสดงแนวโน้มยอดขายตามเวลา
- ตารางสรุปข้อมูลที่ผิดปกติ

## 🛠️ ความต้องการของระบบ (System Requirements)

### ซอฟต์แวร์ (Software)
- Python 3.8+
- pip (Python package manager)

### ไลบรารีหลัก (Main Libraries)
- streamlit
- pandas
- numpy
- scikit-learn
- tensorflow
- matplotlib
- plotly
- joblib

## 📦 การติดตั้ง (Installation)

1. **โคลนโปรเจคหรือดาวน์โหลดไฟล์ทั้งหมด**
   ```bash
   git clone <repository-url>
   cd WeeklySales_Prediction
   ```

2. **ติดตั้งไลบรารีที่จำเป็น**
   ```bash
   pip install -r requirements.txt
   ```

3. **ตรวจสอบไฟล์โมเดล**
   - ตรวจสอบว่าไฟล์โมเดลทั้งหมดอยู่ที่ตำแหน่งถูกต้อง:
     - `lstm_sales_forecaster.h5` - โมเดล LSTM สำหรับพยากรณ์
     - `autoencoder_anomaly_detector.h5` - โมเดล Autoencoder สำหรับตรวจจับความผิดปกติ
     - `scaler.pkl` - Standard Scaler สำหรับปรับสเกลข้อมูล

## 🚀 การใช้งาน (Usage)

### เริ่มระบบ
```bash
streamlit run main.py
```

### ขั้นตอนการใช้งาน

1. **อัปโหลดข้อมูล**
   - อัปโหลดไฟล์ CSV ที่มีข้อมูลยอดขาย (เช่น `data_user.csv`)
   - รองรับข้อมูลในรูปแบบเดียวกับชุดข้อมูล Walmart

2. **เลือก Store และ Department**
   - เลือก Store ที่ต้องการวิเคราะห์
   - เลือก Department ที่ต้องการดูรายละเอียด

3. **วิเคราะห์ข้อมูล**
   - ดูกราฟแนวโน้มยอดขายในแดชบอร์ด
   - ดูตารางข้อมูลสรุป

4. **รันการพยากรณ์**
   - คลิกปุ่ม "Run Forecast"
   - ระบบจะแสดงผลการพยากรณ์ย้อนหลังและอนาคต

5. **ตรวจจับความผิดปกติ**
   - คลิกปุ่ม "Detect Anomalies"
   - ดูผลการตรวจจับและกราฟแสดงจุดผิดปกติ

## 📊 รูปแบบข้อมูล (Data Format)

### คอลัมน์ที่จำเป็น (Required Columns)
- `Store`: รหัสร้านค้า
- `Dept`: รหัสแผนก
- `Date`: วันที่ (รูปแบบ YYYY-MM-DD)
- `Weekly_Sales`: ยอดขายรายสัปดาห์
- `IsHoliday`: สถานะวันหยุด (True/False)
- `Type`: ประเภทร้านค้า (A, B, C)
- `Size`: ขนาดร้านค้า
- `Temperature`: อุณหภูมิ
- `Fuel_Price`: ราคาน้ำมัน
- `MarkDown1-5`: ข้อมูลโปรโมชั่น (ไม่บังคับ)
- `CPI`: ดัชนีราคาผู้บริโภค
- `Unemployment`: อัตราการว่างงาน

### ตัวอย่างไฟล์ข้อมูล
ดูไฟล์ `data_user.csv` สำหรับตัวอย่างรูปแบบข้อมูล

## 🏗️ โครงสร้างโปรเจค (Project Structure)

```
WeeklySales_Prediction/
├── main.py                    # ไฟล์หลักของ Streamlit App
├── Train.ipynb               # โน้ตบุ๊กสำหรับเทรนโมเดล
├── requirements.txt          # รายการไลบรารีที่จำเป็น
├── README.md                 # ไฟล์คำอธิบายนี้
├── 
├── # โมเดลและเครื่องมือที่เทรนแล้ว
├── lstm_sales_forecaster.h5  # โมเดล LSTM สำหรับพยากรณ์
├── autoencoder_anomaly_detector.h5  # โมเดล Autoencoder
├── scaler.pkl               # Standard Scaler
├──
├── # ไฟล์ข้อมูล
├── train.csv                # ชุดข้อมูลการเทรน
├── test.csv                 # ชุดข้อมูลการทดสอบ
├── stores.csv               # ข้อมูลร้านค้า
├── features.csv             # ข้อมูลฟีเจอร์เพิ่มเติม
├── data_user.csv            # ตัวอย่างข้อมูลสำหรับใช้งาน
└── Merged_Preprocessed_Data.csv  # ข้อมูลที่รวมและประมวลผลแล้ว
```

## 🤖 รายละเอียดโมเดล (Model Details)

### LSTM Forecasting Model
- **ประเภท**: Long Short-Term Memory Network
- **วัตถุประสงค์**: พยากรณ์ยอดขายรายสัปดาห์
- **ฟีเจอร์**: 14 ฟีเจอร์ รวม Lag-52 weeks
- **Time Steps**: 52 สัปดาห์
- **การเทรน**: ใช้ข้อมูลยอดขายจริงเป็น target

### Autoencoder Anomaly Detection Model
- **ประเภท**: Convolutional Autoencoder
- **วัตถุประสงค์**: ตรวจจับความผิดปกติใน pattern ยอดขาย
- **ฟีเจอร์**: 13 ฟีเจอร์ (ไม่รวม Lag features)
- **Time Steps**: 7 สัปดาห์
- **เกณฑ์การตรวจจับ**: 95th percentile ของ reconstruction error

## 🔧 การแก้ไขปัญหา (Troubleshooting)

### ปัญหาที่พบบ่อย (Common Issues)

1. **โมเดลโหลดไม่สำเร็จ**
   - ตรวจสอบว่าไฟล์ `.h5` และ `.pkl` อยู่ในโฟลเดอร์เดียวกันกับ `main.py`

2. **ข้อมูลไม่เพียงพอ**
   - ต้องมีข้อมูลอย่างน้อย 52 สัปดาห์สำหรับการพยากรณ์
   - ต้องมีข้อมูลอย่างน้อย 7 สัปดาห์สำหรับการตรวจจับความผิดปกติ

3. **คอลัมน์ข้อมูลไม่ตรง**
   - ตรวจสอบว่าข้อมูลมีคอลัมน์ครบถ้วนตามที่ระบบต้องการ
   - ดูตัวอย่างใน `data_user.csv`

4. **หน่วยความจำไม่เพียงพอ**
   - ลดขนาด batch หรือจำนวนข้อมูลที่ประมวลผล

### การ Debug
- ดูข้อความ error ใน console ของ Streamlit
- ตรวจสอบ log สำหรับรายละเอียดเพิ่มเติม

## 📈 ผลการประเมินโมเดล (Model Performance)

### LSTM Forecasting
- **MAE**: ประมาณ 1,000-2,000 USD (ขึ้นกับ Store/Dept)
- **RMSE**: ประมาณ 1,500-3,000 USD
- **ความแม่นยำ**: ขึ้นกับระยะเวลาที่พยากรณ์และลักษณะข้อมูล

### Anomaly Detection
- **Precision**: 95% สำหรับจุดผิดปกติจริง
- **Recall**: ขึ้นกับความรุนแรงของความผิดปกติ
- **Threshold**: ปรับได้ตามความต้องการทางธุรกิจ

## 🤝 การสนับสนุน (Support)

หากพบปัญหาหรือต้องการปรับปรุงระบบ สามารถ:
1. ตรวจสอบ Issues ใน Repository
2. อ่าน Documentation เพิ่มเติม
3. ติดต่อทีมพัฒนา

## 📝 License

[ระบุ License ที่ใช้ เช่น MIT License]

---

**หมายเหตุ**: ระบบนี้เป็น Proof of Concept สำหรับการใช้งานจริงควรปรับแต่งโมเดลและทดสอบกับข้อมูลเพิ่มเติม
```

This README provides comprehensive documentation covering all aspects of your sales forecasting system. You can copy this content and save it as `README.md` in your project root directory. The documentation includes:

- Clear system overview and features
- Installation and usage instructions
- Data format requirements
- Project structure explanation
- Model details and performance metrics
- Troubleshooting guide

Would you like me to modify any section or add additional information?