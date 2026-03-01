import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from mpl_toolkits.mplot3d import Axes3D

# 读取数据
df = pd.read_csv("nba2k-full.csv")

# 数据预处理：包括之前的数据转换和清洗
def convert_height_to_inches(height_str):
    try:
        feet_inches, meters = height_str.split(' / ')
        feet, inches = feet_inches.split('-')
        total_inches = int(feet) * 12 + int(inches)
        return total_inches
    except ValueError:
        return None

def convert_weight(weight_str):
    try:
        lbs_part = weight_str.split('/')[0].strip()
        lbs_value = float(lbs_part.split()[0])
        return lbs_value
    except (ValueError, IndexError):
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
df['height_inches'] = df['height'].apply(convert_height_to_inches)
df['weight_lbs'] = df['weight'].apply(convert_weight)
df['salary'] = df['salary'].replace({'\$': '', ',': ''}, regex=True).astype(float)
df['nba_entry_age'] = df['draft_year'] - df['b_day']

# 选择数值型特征并处理缺失值
df = df.dropna(subset=['rating', 'height_inches', 'weight_lbs', 'salary'])
numeric_features = df[['rating', 'height_inches', 'weight_lbs', 'nba_entry_age']]

# 标准化数据
scaler = StandardScaler()
X_scaled = scaler.fit_transform(numeric_features)

# 执行 PCA，将数据降到 3 维
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# 绘制 3D 散点图
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')#创建 3D 坐标轴

# 使用薪资进行颜色映射
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
                     c=df['salary'], cmap='viridis', alpha=0.6)
#颜色 c=df['salary'] 映射到薪资，使用 viridis 色系
ax.set_xlabel('Principal Component 1')
ax.set_ylabel('Principal Component 2')
ax.set_zlabel('Principal Component 3')
ax.set_title('3D PCA Visualization of NBA2K Data')

# 添加颜色条
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Salary')

plt.show()
