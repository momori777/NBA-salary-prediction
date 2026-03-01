import crawl_player_exact_data
import requests
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO  # 用于将字符串包装成类似文件的对象
import time
import random
from fake_useragent import UserAgent

ua = UserAgent()

def get_random_headers():
    return {
        "User-Agent": ua.random,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
        "Referer": "https://www.google.com/",
    }

# # 添加 User-Agent 模拟浏览器请求
# headers = {
#     "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
#                    "AppleWebKit/537.36 (KHTML, like Gecko) "
#                    "Chrome/91.0.4472.124 Safari/537.36")
# }
#
# url = "https://www.basketball-reference.com/draft/NBA_2023.html"


def fetch_player_info(player_url):
    """
    Fetches player information (height, weight, salary) from the player's page.
    """
    if pd.isna(player_url):
        # If the player URL is not available
        return "N/A", "N/A", "N/A"

    max_retries = 3
    session = requests.Session()
    session.get("https://www.basketball-reference.com", headers=get_random_headers())  # 预热获取 cookie
    response = session.get(player_url, headers=get_random_headers())
    for attempt in range(max_retries):
        try:
            response = session.get(player_url, headers=get_random_headers())
            response.raise_for_status()  # Check for HTTP errors

            # Introduce a random delay between requests
            time.sleep(random.uniform(1, 3))

            soup = BeautifulSoup(response.content, 'html.parser')

            # Parse height and weight
            height = soup.find('span', itemprop='height')
            weight = soup.find('span', itemprop='weight')

            # Parse salary (if available)
            salary_section = soup.find('div', {'id': 'all_salaries'})
            salary = "N/A"
            if salary_section:
                salary_table = salary_section.find('table')
                if salary_table:
                    # Extract the most recent salary
                    salary_rows = salary_table.find_all('tr')
                    if len(salary_rows) > 1:  # Ensure there are rows with salary data
                        last_row = salary_rows[-1]
                        salary = last_row.find_all('td')[-1].text.strip()

            return (
                height.text.strip() if height else "N/A",
                weight.text.strip() if weight else "N/A",
                salary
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
    """
    Adds height, weight, and salary information to the draft DataFrame.
    """
    draft_df = draft_df.head(30)  # 只处理前30个球员
    draft_df = draft_df.dropna(subset=['Round 1_Player'])  # 删除无效球员

    # Fetch player info
    player_info = draft_df['Player_URL'].apply(fetch_player_info)

    # Add new columns for height, weight, and salary
    draft_df[['Height', 'Weight', 'Salary']] = pd.DataFrame(player_info.tolist(), index=draft_df.index)

    # Calculate ratings (ensure this is done after adding player info)
    draft_df = crawl_player_exact_data.calculate_player_ratings(draft_df)

    return draft_df


def main():
    """
    Main function to fetch draft data, add player info, and display results.
    """
    # Fetch draft data
    draft_df = crawl_player_exact_data.fetch_draft_data()

    # Add height, weight, salary, and ratings
    draft_df = add_player_info(draft_df)

    # Display the top 10 players with their details
    print(draft_df[['Round 1_Player', 'Height', 'Weight', 'Salary', 'Rating']].head(10))


if __name__ == "__main__":
    main()