import crawl_player_exact_data
import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
from fake_useragent import UserAgent

ua = UserAgent()

def get_random_headers():
    return {
        "User-Agent": ua.random,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept-Language": "en-US,en;q=0.5",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
    }

session = requests.Session()  # 使用Session管理会话

def fetch_player_info(player_url):
    try:
        time.sleep(random.uniform(1, 3))  # 随机延迟
        response = session.get(player_url, headers=get_random_headers())
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        height = soup.find('span', itemprop='height')
        height = height.text.strip() if height else "N/A"

        weight = soup.find('span', itemprop='weight')
        weight = weight.text.strip() if weight else "N/A"

        salary = soup.find('p', class_='nba-player-contract')
        salary = salary.text.strip().replace("$", "").replace(",", "") if salary else "N/A"

        return height, weight, salary
    except requests.RequestException as e:
        print(f"Failed to fetch URL {player_url}: {e}")
        return "N/A", "N/A", "N/A"
