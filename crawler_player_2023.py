from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
import requests
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO # 用于将字符串包装成类似文件的对象
import custom_rating


# 添加 User-Agent 模拟浏览器请求
headers = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "  
                   "AppleWebKit/537.36 (KHTML, like Gecko) "  
                   "Chrome/91.0.4472.124 Safari/537.36")
}

# Define the URL for the NBA draft (you can change the year for newer drafts)
url = "https://www.basketball-reference.com/draft/NBA_2023.html"

def fetch_draft_data(url=url):
    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        raise ValueError(f"Failed to fetch page: {response.status_code}")

    soup = BeautifulSoup(response.content, 'html.parser')

    # Debug: Print the HTML content
    # print(soup.prettify())

    # Locate the table
    table = soup.find('table', {'id': 'stats'})

    if table is None:
        raise ValueError("No table with id 'stats' found on the page")

    # Debug: Print the table HTML
    # print(table.prettify())

    # Wrap the HTML string with StringIO to avoid FutureWarning
    html_io = StringIO(str(table))
    draft_df = pd.read_html(html_io, header=[0, 1], flavor='lxml')[0]
        # header=[0,1]表示将第一行和第二行作为表头
        # pandas 会自动将多级表头 (Multi-level header)组合为一个 层级索引 (Hierarchical Index)。
    # Flatten multi-level columns
    draft_df.columns = ['_'.join(col).strip() for col in draft_df.columns]
        # print(draft_df.columns)
        # '_'.join(col).strip()
        # 将 MultiIndex 元组转化为字符串，使用 _ 作为分隔符。
        # 结果: 'Per Game_PTS'将列扁平化
    player_links = table.find_all('a')
    player_url_dict = {}
    for link in player_links:
        href = link.get('href', '')
        if 'players' in href:  # Only process player links
            player_name = link.text.strip()
            player_url = "https://www.basketball-reference.com" + href
            player_url_dict[player_name] = player_url

    # Map player names to URLs
    if 'Round 1_Player' in draft_df.columns:
        draft_df['Player_URL'] = draft_df['Round 1_Player'].map(player_url_dict)
    else:
        raise KeyError("The 'Round 1_Player' column is missing from the DataFrame")
    return draft_df


def calculate_player_ratings(draft_df):
    # 计算并添加每个球员的评分
    draft_df['Rating'] = draft_df.apply(custom_rating.calculate_rating, axis=1)
    return draft_df

def main():
    draft_df = fetch_draft_data(url)

    draft_df = calculate_player_ratings(draft_df)

    print(draft_df[['Round 1_Player', 'Rating']].head())

    #Unnamed : 0 表示原HTML表格中没有明确列名的第一个列

if __name__ == "__main__":
    main()  # 执行主函数


