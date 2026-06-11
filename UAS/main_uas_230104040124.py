import os
import random
from datetime import datetime, timedelta
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, sum, hour

def main():
    print("Inisialisasi Spark Session...")
    spark = SparkSession.builder \
        .appName("SmartHospital") \
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
        .getOrCreate()
        
    print("1. Generate Dummy Data")
    rooms = ['ICU', 'Emergency', 'Pharmacy']
    start_time = datetime.now().replace(minute=0, second=0, microsecond=0)
    
    data = []
    # Data selama 120 menit
    for i in range(120):
        current_time = start_time + timedelta(minutes=i)
        for room in rooms:
            data.append({
                "timestamp": current_time,
                "room": room,
                "patient_count": random.randint(5, 80)
            })
            
    # Buat Pandas DataFrame lalu convert ke Spark DataFrame
    pdf = pd.DataFrame(data)
    spark_df = spark.createDataFrame(pdf)
    
    print("2. Spark Transformation")
    # 2.1. Total pasien per ruangan
    total_pasien_df = spark_df.groupBy("room") \
        .agg(sum("patient_count").alias("total_patient"))
        
    # 2.2. Tren pasien per 15 menit
    tren_pasien_df = spark_df.groupBy(
        window(col("timestamp"), "15 minutes"),
        "room"
    ).agg(sum("patient_count").alias("total_patient"))
    
    # Ekstrak window start agar mudah dibaca di Streamlit (Pandas)
    tren_pasien_df = tren_pasien_df.select(
        col("window.start").alias("time_window"),
        "room",
        "total_patient"
    )
    
    # 2.3. Dataset AI berbasis jam
    ai_dataset_df = spark_df.withColumn("hour", hour(col("timestamp"))) \
        .groupBy("hour", "room") \
        .agg(sum("patient_count").alias("total_patient"))
        
    print("3. Simpan ke Format Parquet")
    # Gunakan mode overwrite dan absolute path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_base = os.path.join(script_dir, "output")
    
    total_pasien_path = os.path.join(output_base, "patient_total")
    tren_pasien_path = os.path.join(output_base, "patient_time")
    ml_data_path = os.path.join(output_base, "ml_data")
    
    # Spark format for windows absolute path requires file:///
    # To be safe, we replace \ with /
    def to_spark_path(path):
        return "file:///" + path.replace("\\", "/")
        
    total_pasien_df.write.mode("overwrite").parquet(to_spark_path(total_pasien_path))
    tren_pasien_df.write.mode("overwrite").parquet(to_spark_path(tren_pasien_path))
    ai_dataset_df.write.mode("overwrite").parquet(to_spark_path(ml_data_path))
    
    print(f"Data berhasil disimpan di: {output_base}")
    
    # Analisis jam pasien tertinggi
    print("Analisis jam pasien tertinggi:")
    highest_hour_df = ai_dataset_df.groupBy("hour") \
        .agg(sum("total_patient").alias("grand_total")) \
        .orderBy(col("grand_total").desc())
    
    highest_hour_df.show(1)

if __name__ == "__main__":
    main()
