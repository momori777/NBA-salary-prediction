import pandas as pd
import joblib
from crawler_player_2023 import fetch_draft_data, calculate_player_ratings
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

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

merged_df['Salary'] = merged_df['Salary'].replace({'\$': '', ',': ''}, regex=True).astype(float)

merged_df.drop(columns=['Round 1_Player'], inplace=True)

print(merged_df.head())

# 加载线性回归模型
lr_model = joblib.load('models/nba_salary_predictor.pkl')

# 加载 SGD 模型
sgd_model = joblib.load('models/nba_salary_predictor_sgd.pkl')

data_2023 = {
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
}

df_2023 = pd.DataFrame(data_2023)

ratings_df = merged_df[['Player', 'Rating']]

df_2023 = pd.merge(df_2023, ratings_df, on='Player', how='left')

print(df_2023.head())

# 转换工具函数
def convert_height_to_inches(height_str):
    feet, inches = height_str.split('-')
    return int(feet) * 12 + int(inches)

def convert_weight(weight_str):
    return int(weight_str.replace("lb", ""))


# 清洗并转换特征
df_2023['Height'] = df_2023['Height'].apply(convert_height_to_inches)
df_2023['Weight'] = df_2023['Weight'].apply(convert_weight)

df_2023.rename(columns={
    'Rating': 'rating',
    'Height': 'height_inches',
    'Weight': 'weight_lbs'
},inplace=True)

# 提取预测特征矩阵
X_new = df_2023[['rating', 'height_inches', 'weight_lbs']]

# 标准化特征
scaler = StandardScaler()
X_new_scaled = scaler.fit_transform(X_new)


df_2023['Predicted Salary_lr'] = lr_model.predict(X_new_scaled)

df_2023['Predicted Salary_SGD'] = sgd_model.predict(X_new_scaled)

# print(merged_df.info())
# print(merged_df.describe())
print(df_2023.head())

# print("Missing values:", df_2023.isnull().sum())
print("Model coefficients:", lr_model.coef_)
print("Model coefficients:", sgd_model.coef_)

actual_salary = merged_df[['Player', 'Salary']]

df_2023 = pd.merge(df_2023, actual_salary, on='Player', how='left')

df_2023.rename(columns={'Salary': 'actual_salary'}, inplace=True)

print(df_2023.head())


# 绘制散点图
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.scatter(df_2023['actual_salary'], df_2023['Predicted Salary_lr'], alpha=0.7, color='blue')

# 添加参考线：实际薪资 = 预测薪资
plt.plot([df_2023['actual_salary'].min(), df_2023['actual_salary'].max()],
         [df_2023['actual_salary'].min(), df_2023['actual_salary'].max()],
         color='red', linestyle='--', label="Ideal Prediction")

# 图形标题和标签
plt.title("Actual Salary vs LR Predicted Salary", fontsize=16)
plt.xlabel("Actual Salary", fontsize=14)
plt.ylabel("Predicted Salary", fontsize=14)
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)
plt.scatter(df_2023['actual_salary'], df_2023['Predicted Salary_SGD'], alpha=0.7, color='blue')

# 添加参考线：实际薪资 = 预测薪资
plt.plot([df_2023['actual_salary'].min(), df_2023['actual_salary'].max()],
         [df_2023['actual_salary'].min(), df_2023['actual_salary'].max()],
         color='red', linestyle='--', label="Ideal Prediction")

# 图形标题和标签
plt.title("Actual Salary vs SGD Predicted Salary", fontsize=16)
plt.xlabel("Actual Salary", fontsize=14)
plt.ylabel("Predicted Salary", fontsize=14)
plt.legend()
plt.grid(True)
plt.show()