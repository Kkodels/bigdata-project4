# MAIN SCRIPT: Smart Retail Visitor Prediction System
# ===================================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, sum as _sum, hour
import random
from datetime import datetime, timedelta
import os
import shutil

# Wajib menggunakan Absolute Path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ==========================================
# 1. INIT SPARK
# ==========================================
spark = SparkSession.builder \
    .appName("UTS_Retail_Visitor_Genap") \
    .config("spark.sql.parquet.compression.codec", "snappy") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
print("Spark Ready! Memulai pembuatan data dan agregasi...")

# Membersihkan output folder lama
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. GENERATE DATA (180 Menit)
# ==========================================
zones = ["FoodCourt", "FashionArea", "Cinema"]
start_time = datetime(2026, 5, 7, 10, 0) # Asumsi mall buka jam 10 pagi
sensor_data = []

# Generate data 180 menit dengan random 10-500 pengunjung
for i in range(180):
    for z in zones:
        sensor_data.append((
            start_time + timedelta(minutes=i),
            z,
            random.randint(10, 500)
        ))

# Buat DataFrame Spark
df = spark.createDataFrame(sensor_data, ["timestamp", "zone", "visitor_count"])

# ==========================================
# 3. SPARK TRANSFORMATION
# ==========================================
# 1. Total pengunjung tiap zona
total_df = df.groupBy("zone").agg(_sum("visitor_count").alias("total_visitor"))

# 2. Tren pengunjung tiap 15 menit
time_df = df.groupBy(
    window(col("timestamp"), "15 minutes"), 
    "zone"
).agg(_sum("visitor_count").alias("total_visitor"))

# 3. Dataset AI berdasarkan hour
ml_df = df.withColumn("hour", hour(col("timestamp")))

# ==========================================
# 4. SIMPAN PARQUET
# ==========================================
def save_parquet(dataframe, folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)
    print(f"Menyimpan {folder_name} ke: {path}")
    dataframe.write.mode("overwrite").parquet(path)

try:
    save_parquet(total_df, "visitor_total")
    save_parquet(time_df, "visitor_time")
    save_parquet(ml_df, "ml_visitor")
    print("\n[SUCCESS] Semua data Parquet berhasil dibuat!")
except Exception as e:
    print(f"\n[ERROR] Gagal menulis Parquet: {e}")

# Tutup koneksi
spark.stop()