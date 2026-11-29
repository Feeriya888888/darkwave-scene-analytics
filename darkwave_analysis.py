import pandas as pd
import numpy as np

# 1. Загрузка данных
df = pd.read_csv("darkwave_artists_dataset.csv")

# 2. Базовая статистика по ключевым метрикам
summary_stats = df[["monthly_listeners", "followers", "avg_bpm", "danceability", "valence"]].describe()
print("=== Базовая статистика ===")
print(summary_stats)

# 3. Топ-10 исполнителей по ежемесячным слушателям
top_10 = df.sort_values(by="monthly_listeners", ascending=False).head(10)
print("\n=== Топ-10 по слушателям ===")
print(top_10[["artist", "country", "subgenre", "monthly_listeners", "follower_to_listener_ratio"]])

# 4. Группировка по поджанрам
subgenre_analysis = df.groupby("subgenre").agg(
    artists_count=("artist", "count"),
    median_listeners=("monthly_listeners", "median"),
    mean_bpm=("avg_bpm", "mean"),
    mean_danceability=("danceability", "mean"),
    mean_valence=("valence", "mean")
).sort_values(by="median_listeners", ascending=False)
print("\n=== Анализ по поджанрам ===")
print(subgenre_analysis)

# 5. Корреляция аудио-признаков и популярности
corr_matrix = df[["monthly_listeners", "followers", "avg_bpm", "danceability", "valence", "energy_index"]].corr()
print("\n=== Матрица корреляций ===")
print(corr_matrix["monthly_listeners"].sort_values(ascending=False))

# 6. Сегментация по эпохам формирования
era_analysis = df.groupby("era", observed=False).agg(
    count=("artist", "count"),
    avg_listeners=("monthly_listeners", "mean"),
    median_listeners=("monthly_listeners", "median"),
    avg_ratio=("follower_to_listener_ratio", "mean")
)
print("\n=== Сравнение эпох ===")
print(era_analysis)
