import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor
# SGD,随机梯度下降
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import joblib

# 预处理数据
df = pd.read_csv("nba2k-full.csv")
print(df.columns)

# 定义处理函数
def convert_height_to_inches(height_str):
    try:
        feet_inches, meters = height_str.split(' / ')
        feet, inches = feet_inches.split('-')
        total_inches = int(feet) * 12 + int(inches)
        return total_inches
    except ValueError as e:
        return None

def convert_weight(weight_str):
    try:
        lbs_part = weight_str.split('/')[0].strip()
        lbs_value = float(lbs_part.split()[0])
        return lbs_value
    except (ValueError, IndexError) as e:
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


# 数据转换
df['b_day'] = df['b_day'].apply(draw_date).astype('float').astype('int64')
df['b_day'] = df['b_day'].apply(convert_to_full_year)
df['nba_entry_age'] = df['draft_year'] - df['b_day']
df['height_inches'] = df['height'].apply(convert_height_to_inches)
df['weight_lbs'] = df['weight'].apply(convert_weight)
df['salary'] = df['salary'].replace({'\$': '', ',': ''}, regex=True).astype(float)

# 处理缺失数据
df = df.dropna(subset=['rating', 'height_inches', 'weight_lbs', 'salary'])

# 特征矩阵 X 和目标变量 y
X = df[['rating', 'height_inches', 'weight_lbs']]
y = df['salary']

# 拆分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)

# 标准化特征
scaler = StandardScaler()
# A normal distribution with a mean of 0 and a standard deviation of 1.
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 初始化 SGDRegressor，设置 max_iter=1 和 warm_start=True 来进行迭代训练
model = SGDRegressor(
    max_iter=1, # Perform one epoch per fit
    warm_start=True, # Continue learning from previous state
    shuffle=False,  # Keep data order consistent across epochs
    penalty='l2', # 不使用正则化
    learning_rate='constant',#'adaptive'（自适应学习率）和 'invscaling'（逐渐减小学习率）。
    eta0=0.0003,#初始学习率
    random_state=42
)

# 用来存储每次迭代的权重
weights_history = []

# 设置训练的总迭代次数
epochs = 100

# 进行迭代训练并记录每次迭代的损失
for epoch in range(epochs):
    # 每次训练一次并更新参数
    model.partial_fit(X_train_scaled, y_train)
    weights_history.append(model.coef_.copy())  # Copy weights to store them correctly

    if epoch % 10 == 0:
        print(f"Epoch{epoch}: Coefficients = {model.coef_}")

weights_history = np.array(weights_history)

plt.figure(figsize=(10, 6))

feature_names = ['rating', 'height_inches', 'weight_lbs']

for i, feature_name in enumerate(feature_names):
    plt.plot(range(epochs), weights_history[:, i], label=feature_name)

plt.title('Feature Weights Update during SGD Training')
plt.xlabel('Epochs')
plt.ylabel('Weight Value')
plt.legend()
plt.grid(True)
plt.show()

joblib.dump(model, 'models/nba_salary_predictor_sgd.pkl')
