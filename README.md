# Nova Bank - End-to-End Credit Risk Machine Learning Pipeline

![Architecture Diagram](https://img.shields.io/badge/Architecture-End--to--End-brightgreen)
![DuckDB](https://img.shields.io/badge/Database-DuckDB-yellow) ![dbt](https://img.shields.io/badge/Transform-dbt-orange) ![Dagster](https://img.shields.io/badge/Orchestrator-Dagster-blue) ![MLflow](https://img.shields.io/badge/MLOps-MLflow-blueviolet) ![Streamlit](https://img.shields.io/badge/App-Streamlit-red)
![Python](https://img.shields.io/badge/Python-3.10-blue)

Dự án này là một hệ thống **Data & Machine Learning Pipeline hoàn chỉnh (End-to-End)** phục vụ cho bài toán đánh giá và dự đoán Rủi ro Tín dụng (Credit Risk) của Nova Bank. Hệ thống lấy dữ liệu thô, xử lý, huấn luyện mô hình Trí tuệ nhân tạo (AI) và trực quan hóa kết quả trên Dashboard.

---

## Kiến trúc Hệ thống (Architecture)

Dưới đây là sơ đồ luồng đi của dữ liệu (Data Flow) và cách các công nghệ tương tác với nhau trong hệ thống:

![Project Architecture](images/Project_Architect.png)

Quy trình hoạt động của dự án được tự động hóa hoàn toàn với 4 phân hệ (layer) chính:

### 1. Trích xuất (Data Ingestion Layer)
- **Nguồn dữ liệu:** File Excel `Credit_Risk_Dataset.xlsx` lưu trữ nội bộ.
- **Xử lý:** Sử dụng thư viện `Pandas` để nạp dữ liệu vào bộ nhớ, tiến hành xử lý các giá trị rỗng (Missing values) bằng phương pháp điền trung vị (Median Imputation) cho các cột quan trọng.
- **Lưu trữ:** Dữ liệu sau khi làm sạch cơ bản được nạp trực tiếp vào **DuckDB** - một hệ quản trị CSDL siêu tốc dành cho phân tích (OLAP), tại schema `raw` (bảng `raw.credit_risk_data`).

### 2. Chuyển đổi (Transformation Layer - dbt)
- **Công cụ:** Sử dụng **dbt (data build tool)** kết nối trực tiếp với DuckDB thông qua adapter `dbt-duckdb`.
- **Nhiệm vụ:** Biến đổi dữ liệu từ tầng Raw lên tầng Mart (Data Warehouse Data Mart). dbt sẽ tự động tính toán các biến (Feature Engineering), chuẩn hóa tên cột và lọc các bản ghi lỗi, xuất ra bảng `mart_credit_risk`. Bảng này đóng vai trò là "Single Source of Truth" cho toàn bộ quá trình Machine Learning và Dashboard phía sau.

### 3. Điều phối & Học Máy (Orchestration & MLOps Layer)
- **Điều phối (Dagster):** Đóng vai trò "nhạc trưởng" (Orchestrator). Dagster kết nối 3 bước: Ingestion -> dbt Transformation -> ML Training thành một chuỗi tự động hoàn toàn (Pipeline/Assets). Khi có dữ liệu mới, chỉ cần ấn nút trên Dagster là toàn bộ hệ thống sẽ chạy lại từ đầu đến cuối một cách tuần tự và an toàn.
- **Huấn luyện (Scikit-Learn):** Đọc dữ liệu chuẩn từ tầng Mart, tiến hành mã hóa biến phân loại (One-Hot Encoding) và cân bằng dữ liệu bằng thuật toán **SMOTE** (do số lượng hồ sơ "Default" thường ít hơn rất nhiều so với hồ sơ tốt). Thuật toán **Random Forest** được chọn để huấn luyện phân loại rủi ro.
- **Quản lý Vòng đời (MLflow):** Mỗi lần Dagster chạy huấn luyện, **MLflow** sẽ theo dõi (track) toàn bộ thông số (Parameters), độ chính xác (ROC-AUC, Precision, Recall) và lưu trữ trực tiếp File Model tốt nhất vào Registry.

### 4. Trực quan hóa (Serving & Visualization Layer)
- **Công cụ:** **Streamlit** kết hợp **Plotly**.
- **Dashboard (Analytics):** Kết nối trực tiếp vào DuckDB (tầng Mart) để query và vẽ ra 22 biểu đồ tương tác, cung cấp cái nhìn toàn cảnh về tình hình tín dụng của Nova Bank (Phân khúc nợ, rủi ro theo độ tuổi, quốc gia, tỷ lệ nợ/thu nhập, v.v.).
- **AI Prediction:** Gọi hàm kết nối qua API của MLflow để tải về mô hình Random Forest tốt nhất hiện tại. Cho phép nhân viên ngân hàng nhập thông tin khách hàng mới lên Form và nhận kết quả dự đoán "Phê duyệt" hay "Từ chối" kèm xác suất trong chưa tới 1 giây.

---

## Công nghệ sử dụng (Tech Stack)

- **Database:** DuckDB
- **Data Transformation:** dbt (Data Build Tool)
- **Data Orchestration:** Dagster
- **Machine Learning:** Scikit-learn (Random Forest Classifier), Imbalanced-learn (SMOTE)
- **MLOps:** MLflow
- **Frontend / Dashboard:** Streamlit, Plotly
- **Deployment:** Docker & Docker Compose

---

## 📂 Cấu trúc thư mục (Project Structure)

```text
Credit_Risk_Machine_Learning/
│
├── data/                    # Nơi chứa database DuckDB (được tạo tự động)
├── dataset/                 # Dữ liệu nguồn (Credit_Risk_Dataset.xlsx)
├── dbt_project/             # Mã nguồn xử lý dữ liệu dbt (models, marts)
├── mlruns/                  # Thư mục lưu trữ Model Artifacts của MLflow
├── models/                  # Lưu cấu trúc features cho dự đoán
├── src/                     # Source code chính của Python
│   ├── app.py               # Mã nguồn giao diện Streamlit Dashboard & AI Prediction
│   ├── dagster_pipeline.py  # Định nghĩa các Asset (Pipeline) cho Dagster
│   ├── ingestion.py         # Script đẩy dữ liệu từ Excel vào DuckDB
│   └── train.py             # Script huấn luyện mô hình Machine Learning
│
├── docker-compose.yml       # Cấu hình triển khai hệ thống đa container
├── Dockerfile               # File đóng gói môi trường Python
├── requirements.txt         # Các thư viện phụ thuộc
└── README.md                # Tài liệu dự án
```

---

## Hướng dẫn cài đặt và chạy dự án (How to run)

Dự án được đóng gói hoàn toàn bằng **Docker**, do đó bạn không cần cài đặt rườm rà các thư viện Python lên máy tính cá nhân.

### Bước 0: Chuẩn bị Dữ liệu (Dataset)
Vì lý do bảo mật và kích thước file, dữ liệu gốc không được đẩy lên GitHub. Bạn vui lòng tải file dữ liệu từ link dưới đây:
🔗 **[Tải Credit Risk Dataset tại đây (Google Drive)](https://drive.google.com/drive/folders/1dnWdV7uZtrIF7U1HFW3OIcfCStcwpW33?fbclid=IwY2xjawSJHcBleHRuA2FlbQIxMABicmlkETF4ajFIWkw5S2F6OUZOV1Foc3J0YwZhcHBfaWQQMjIyMDM5MTc4ODIwMDg5MgABHjzXr-bzUZlhtDmp3j9Jbdqk8_8_rRHBlK_X1GQqjAYSZoffBck5r_396b-u_aem_LkSJELu6tbqG3LuPr4hybg)**

Sau khi tải về, hãy đặt file Excel vào thư mục `dataset/` và đảm bảo tên file là `Credit_Risk_Dataset.xlsx`.

### Bước 1: Khởi động hệ thống
Mở Terminal / Command Prompt tại thư mục dự án và chạy lệnh:
```bash
docker-compose up --build -d
```
Lệnh này sẽ khởi chạy đồng thời 3 container (3 dịch vụ) chạy ngầm:
1. `credit_risk_dagster` (Cổng 3000)
2. `credit_risk_mlflow` (Cổng 5000)
3. `credit_risk_streamlit` (Cổng 8501)

### Bước 2: Chạy Pipeline bằng Dagster
Truy cập giao diện Dagster tại: **http://localhost:3000**
- Bấm vào mục **Assets** hoặc **Overview**.
- Chọn **Materialize All** để bắt đầu chạy luồng dữ liệu tự động: `raw_data` -> `dbt_models` -> `ml_model`.
- Chờ đến khi quá trình Materialize báo thành công màu xanh lá.

### Bước 3: Xem kết quả Mô hình tại MLflow
Truy cập giao diện MLOps tại: **http://localhost:5000**
- Tại đây bạn sẽ thấy Experiment `Credit_Risk_Prediction`.
- Bấm vào để xem các thông số siêu tham số (Hyperparameters), chỉ số đánh giá (ROC-AUC, Precision, Recall) và các Model đã được lưu.

### Bước 4: Khám phá Dashboard & Trải nghiệm AI
Truy cập Ứng dụng Streamlit tại: **http://localhost:8501**
- Sử dụng **Thanh điều hướng (Sidebar)** để xem 22 biểu đồ phân tích dữ liệu trực quan chuyên sâu.
- Đặc biệt: Chọn Tab **Nhóm 7: AI Prediction** để nhập thông tin khách hàng giả định. Ứng dụng sẽ tự động tải AI Model xịn nhất từ MLflow và dự đoán ngay lập tức xem khách hàng này có rủi ro vỡ nợ (Default) hay không!

---

## Dừng hệ thống
Khi muốn tắt toàn bộ dự án, bạn chỉ cần chạy:
```bash
docker-compose down
```

---
