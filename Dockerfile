FROM python:3.10-slim

# Ngăn chặn Python sinh ra các file .pyc
ENV PYTHONDONTWRITEBYTECODE 1
# Bật chế độ unbuffered để xem log realtime
ENV PYTHONUNBUFFERED 1

WORKDIR /app

# Cài đặt một số thư viện hệ thống cần thiết cho DuckDB/dbt
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Cài đặt thư viện Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ code vào trong container
COPY . .

CMD ["bash"]
