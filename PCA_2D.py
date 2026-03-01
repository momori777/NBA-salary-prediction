import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
# 主成分分析（PCA）
from sklearn.preprocessing import StandardScaler

# 读取数据
df = pd.read_csv("nba2k-full.csv")


def convert_height_to_inches(height_str):
    try:
        # Split by '/' and handle the first part (feet-inches to inches)
        feet_inches, meters = height_str.split(' / ')
        feet, inches = feet_inches.split('-')
        total_inches = int(feet) * 12 + int(inches)
        return total_inches
    except ValueError as e:
        print(f"Error converting height: {e}, defaulting to NaN")
        return None

def convert_weight(weight_str):
    try:
        # Split the string into parts and extract the pounds
        lbs_part = weight_str.split('/')[0].strip() #get the first part,libs
        lbs_value = float(lbs_part.split()[0])

        return lbs_value
    except (ValueError, IndexError) as e:
        print(f"Error converting weight: {weight_str}, defaulting to NaN")
        return None

def draw_date(date_str):
    try:
        dd, mm, yy = date_str.split('/')
        return(yy) if yy.isdigit() else None
    except ValueError as e:
        print(f"Error drawing: {e}")
        return None

def convert_to_full_year(two_digit_year):
    if two_digit_year < 100:
        if two_digit_year <= 20:
            return int("20"+ str(two_digit_year).zfill(2))
        else:
            return int("19"+ str(two_digit_year).zfill(2))
    return None

df['b_day'] = df['b_day'].apply(draw_date).astype('float').astype('int64')
df['b_day'] = df['b_day'].apply(convert_to_full_year)
df['nba_entry_age'] = df['draft_year'] - df['b_day']
df['height_inches'] = df['height'].apply(convert_height_to_inches)
df['weight_lbs'] = df['weight'].apply(convert_weight)
df['salary'] = df['salary'].replace({'\$': '', ',': ''}, regex=True).astype(float)
df = df.dropna(subset=['rating', 'height_inches', 'weight_lbs', 'salary'])

numeric_features = df[['b_day', 'nba_entry_age', 'height_inches', 'weight_lbs']]

# 标准化数据
scaler = StandardScaler()
X_scaled = scaler.fit_transform(numeric_features)

# 应用 PCA 降维到 2 维
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 可视化 PCA 结果
plt.figure(figsize=(10, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df.loc[numeric_features.index, 'salary'], cmap='viridis', alpha=0.6)
plt.colorbar(label='Salary')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA Visualization of NBA2K Data')
plt.grid(True)
plt.show()
