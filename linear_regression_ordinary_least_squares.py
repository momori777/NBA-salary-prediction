from sklearn.model_selection import train_test_split
# train_test_split：用于将数据集拆分成训练集和测试集。
from sklearn.linear_model import LinearRegression
# LinearRegression：线性回归模型，用于训练和预测数据。
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# mean_absolute_error：评估模型的平均绝对误差。
# mean_squared_error：评估模型的平均平方误差。
# r2_score：计算模型的R²值，衡量模型对数据的拟合程度。
from sklearn.preprocessing import StandardScaler
import pandas as pd
import joblib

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

def remove_outliers(df, col_name):
    Q1 = df[col_name].quantile(0.25)
    Q3 = df[col_name].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[(df[col_name] >= lower_bound) & (df[col_name] <= upper_bound)]
    return df

# df = remove_outliers(df,'height_inches')
# df = remove_outliers(df, 'weight_lbs')
# df = remove_outliers(df, 'salary')
#not delete will be more accurate

# Assume 'salary' is the target variable and select relevant features
X = df[['rating', 'height_inches', 'weight_lbs']]
# X 是模型的特征矩阵，包含了 rating 和 nba_entry_age 这两个特征。
# X 中的每个特征都被加权
#X: The feature matrix, including rating (player rating), height_inches (height in inches), weight_lbs (weight in pounds), and nba_entry_age (age when entering the NBA).
#y: The target variable, representing the player's salary.
y = df['salary']
# y 是目标变量，表示球员的薪资 salary。

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)
#reproducibility,保证每次结果相同

# 标准化特征
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# # 保存标准化器
# joblib.dump(scaler, 'models/scaler.pkl')

# Initialize the model
model = LinearRegression()

# Train the model
model.fit(X_train_scaled, y_train)

# model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
# mae: 平均绝对误差，是预测值与实际值之间绝对差值的平均数。值越小表示模型的预测精度越高。
mse = mean_squared_error(y_test, y_pred)
# mse: 均方误差，是预测值与实际值之间差值的平方的平均数。值越小表示模型的预测精度越高。
r2 = r2_score(y_test, y_pred)
# r2: 决定系数（R²），是模型的拟合优度衡量指标。其值越接近 1 表示模型越能解释数据的变化，越接近 0 表示模型无法解释数据的变化。
print(f'MAE: {mae}, MSE: {mse}, R²: {r2}')

# Mean Absolute Error (MAE): The average absolute difference between predicted and actual values.
# Mean Squared Error (MSE): The average squared difference between predicted and actual values.
# R-squared (R²): A statistical measure that represents the proportion of variance for a dependent variable that's explained by the independent variables in the model.

# 训练完模型后，保存模型
joblib.dump(model, 'models/nba_salary_predictor.pkl')

# 保存完成后，可以查看文件是否创建成功
print("Model saved to 'nba_salary_predictor.pkl'")