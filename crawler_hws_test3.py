import crawler_player_2023
import requests
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO  # 用于将字符串包装成类似文件的对象
import time
import random

# time.sleep(random.uniform(1, 3))  # Pause for 1-3 seconds
# 添加 User-Agent 模拟浏览器请求
headers = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "  
                   "AppleWebKit/537.36 (KHTML, like Gecko) "  
                   "Chrome/91.0.4472.124 Safari/537.36")
}

url = "https://www.basketball-reference.com/draft/NBA_2023.html"

def fetch_player_info(player_url):
    if pd.isna(player_url):
        # If the player URL is not available
        return "N/A", "N/A", "N/A"

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.get(player_url, headers=headers)
            response.raise_for_status()  # Check for HTTP errors

            # Introduce a random delay between requests
            time.sleep(random.uniform(1, 3))

            soup = BeautifulSoup(response.content, 'html.parser')
            height = soup.find('span', itemprop='height')
            weight = soup.find('span', itemprop='weight')
            salary = soup.find('div', {'id': 'all_salaries'})  # Adjust based on actual HTML structure

            return (
                height.text.strip() if height else "N/A",
                weight.text.strip() if weight else "N/A",
                "N/A"  # Salary info may not be available for new players
            )
        except requests.HTTPError as http_err:
            if response.status_code == 429:
                print(f"Rate limit exceeded for {player_url}. Retrying in 10 seconds...")
                time.sleep(10)
                continue
            else:
                print(f"HTTP error occurred for {player_url}: {http_err}")
                return "N/A", "N/A", "N/A"
        except Exception as err:
            print(f"An error occurred for {player_url}: {err}")
            return "N/A", "N/A", "N/A"
    return "N/A", "N/A", "N/A"  # Return N/A after max retries
def add_player_info(draft_df):
    draft_df = draft_df.head(30) # 只处理前30个球员
    draft_df = draft_df.dropna(subset=['Round 1_Player'])  # 删除无效球员

    # Fetch player info
    player_info = draft_df['Player_URL'].apply(fetch_player_info)

    draft_df[['Height', 'Weight', 'Salary']] = pd.DataFrame(player_info.tolist(), index=draft_df.index)
    return draft_df

def main():
    draft_df = crawler_player_2023.fetch_draft_data()
    draft_df = add_player_info(draft_df)
    print(draft_df[['Round 1_Player', 'Height', 'Weight', 'Salary', 'Rating']].head(10))

if __name__ == "__main__":
    main()