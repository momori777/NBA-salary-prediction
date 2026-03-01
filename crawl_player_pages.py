import requests
from bs4 import BeautifulSoup
import pandas as pd
from io import StringIO  # 用于将字符串包装成类似文件的对象

# Define the URL for the NBA draft (you can change the year for newer drafts)
url = "https://www.basketball-reference.com/draft/NBA_2023.html"

# Send a request to get the page content
response = requests.get(url)

# Parse the HTML content using BeautifulSoup
soup = BeautifulSoup(response.content, 'html.parser')  # Here we define 'soup'

# Extract player names and their corresponding URLs
player_links = [a['href'] for a in soup.find_all('a', href=True) if '/players/' in a['href']]

# Print the extracted player links
print(player_links)
#抓取每个球员界面


# Define a function to scrape player details
def get_player_details(player_url):
    player_page = requests.get(f'https://www.basketball-reference.com{player_url}')
    player_soup = BeautifulSoup(player_page.content, 'html.parser')

    # Extract birthdate and rating (if available)
    try:
        birthdate = player_soup.find('span', {'itemprop': 'birthDate'}).text.strip()
        rating = player_soup.find('span', {'class': 'nba-player-rating'}).text.strip()  # Example class, adjust if needed
        return birthdate, rating
    except AttributeError:
        return None, None

# Loop through the player links to collect data
players_data = []
for link in player_links:
    birthdate, rating = get_player_details(link)
    if birthdate and rating:
        players_data.append({'birthdate': birthdate, 'rating': rating})

# Convert to DataFrame
new_player_df = pd.DataFrame(players_data)
print(new_player_df.head())