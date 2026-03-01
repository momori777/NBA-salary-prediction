import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from crawler_player_2023 import fetch_draft_data, calculate_player_ratings
import joblib

data = {
    "Player": [
        "Victor Wembanyama", "Brandon Miller", "Scoot Henderson", "Amen Thompson", "Ausar Thompson",
        "Anthony Black", "Bilal Coulibaly", "Jarace Walker", "Taylor Hendricks", "Cason Wallace",
        "Jett Howard", "Dereck Lively II", "Gradey Dick", "Jordan Hawkins", "Kobe Bufkin",
        "Keyonte George", "Jalen Hood-Schifino", "Jaime Jaquez Jr.", "Brandin Podziemski", "Cam Whitmore",
        "Noah Clowney", "Dariq Whitehead", "Kris Murray", "Olivier-Maxence Prosper", "Marcus Sasser",
        "Ben Sheppard", "Nick Smith Jr.", "Brice Sensabaugh", "Julian Strawther", "Kobe Brown"
    ],
    "Height": [
        "7-4", "6-9", "6-2", "6-7", "6-7", "6-7", "6-6", "6-8", "6-9", "6-4",
        "6-8", "7-1", "6-6", "6-5", "6-4", "6-4", "6-6", "6-6", "6-5", "6-7",
        "6-10", "6-7", "6-8", "6-8", "6-2", "6-6", "6-5", "6-6", "6-7", "6-7"
    ],
    "Weight": [
        "209lb", "200lb", "202lb", "209lb", "215lb", "198lb", "195lb", "240lb", "210lb", "205lb",
        "215lb", "230lb", "205lb", "195lb", "195lb", "185lb", "215lb", "225lb", "205lb", "232lb",
        "210lb", "220lb", "220lb", "230lb", "195lb", "190lb", "185lb", "235lb", "205lb", "250lb"
    ],
    "Salary": [
        "$12160680", "$10880400", "$9,770,880", "$8,809,320", "$7,977,480", "$7,245,480", "$6,614,280", "$6,059,520", "$5,569,920", "$5,291,400",
        "$5,026,800", "$4,775,640", "$4,536,720", "$4,310,160", "$4,094,280", "$3,889,800", "$3,695,040", "$3,510,600", "$3,352,440", "$3,218,160",
        "$3,089,520", "$2,966,040", "$2,847,480", "$2,733,720", "$2,624,040", "$2,537,160", "$2,463,960", "$2,448,600", "$2,431,080", "$2,413,320"
    ]
}

# 添加 User-Agent 模拟浏览器请求
headers = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "  
                   "AppleWebKit/537.36 (KHTML, like Gecko) "  
                   "Chrome/91.0.4472.124 Safari/537.36")
}

# Define the URL for the NBA draft (you can change the year for newer drafts)
url = "https://www.basketball-reference.com/draft/NBA_2023.html"

draft_df = fetch_draft_data(url)

draft_df = calculate_player_ratings(draft_df)

# 将数据转换为 DataFrame
df = pd.DataFrame(data)

df['Player'] = df['Player'].str.strip()

merged_df = pd.merge(df, draft_df[['Round 1_Player', 'Rating']], left_on='Player', right_on='Round 1_Player', how='left')

merged_df.drop(columns=['Round 1_Player'], inplace=True)

print(merged_df.head())

model = joblib.load('models/nba_salary_predictor.pkl')

# # 保存为 CSV 文件
# csv_filename = "players_data.csv"
# df.to_csv(csv_filename, index=False, encoding="utf-8")
#
# print(f"CSV 文件已成功创建，保存在 {csv_filename} 中。")

# 清理并转换数据
def convert_height_to_inches(height_str):
    feet, inches = height_str.split('-')
    total_inches = int(feet) * 12 + int(inches.split()[0])
    return total_inches

def convert_weight(weight_str):
    return int(weight_str.replace("lb", "").strip())

def clean_salary(salary_str):
    return int(salary_str.replace("$", "").replace(",", ""))

# merged_df['Height'] = merged_df['Height'].apply(convert_height_to_inches)
# merged_df['Weight'] = merged_df['Weight'].apply(convert_weight)
# merged_df['Salary'] = merged_df['Salary'].apply(clean_salary)
#
# # 特征矩阵 X 和目标变量 y
# X = merged_df[['Height', 'Weight', 'Rating']]  # 包含评分的特征矩阵
# y = merged_df['Salary']
#
# # 拆分数据集
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # 标准化特征
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# 加载线性回归模型
lr_model = joblib.load('models/nba_salary_predictor.pkl')

# 加载 SGD 模型
sgd_model = joblib.load('models/nba_salary_predictor_sgd.pkl')

# 使用加载的模型进行预测
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_sgd = sgd_model.predict(X_test_scaled)

# 可视化结果对比
plt.figure(figsize=(12, 6))

# 线性回归：实际 vs 预测+
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_lr, color='blue', label='Linear Regression')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Ideal Fit')
plt.title('Linear Regression: Actual vs Predicted')
plt.xlabel('Actual Salary')
plt.ylabel('Predicted Salary')
plt.legend()

# SGD 回归：实际 vs 预测
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_sgd, color='green', label='SGD Regressor')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--', label='Ideal Fit')
plt.title('SGD Regressor: Actual vs Predicted')
plt.xlabel('Actual Salary')
plt.ylabel('Predicted Salary')
plt.legend()

plt.tight_layout()
plt.show()

# 打印预测结果的一部分
print(f"Linear Regression Predictions: {y_pred_lr[:5]}")
print(f"SGD Regressor Predictions: {y_pred_sgd[:5]}")
