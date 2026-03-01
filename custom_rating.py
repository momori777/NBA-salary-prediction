import pandas as pd

def calculate_rating(row):
    # 检查并提取每个统计值，处理潜在的缺失值或无效数据
    try:
        pts = row['Per Game_PTS'] if 'Per Game_PTS' in row else row['Totals_PTS']
        trb = row['Per Game_TRB'] #每场篮板。
        ast = row['Per Game_AST'] #每场助攻。
        fg_pct = row['Shooting_FG%'] #投篮命中率。
        three_pct = row['Shooting_3P%'] #三分命中率。
        total_games = row['Totals_G']  # 总场次
        advanced_ws = row['Advanced_WS']  # 胜利贡献值
        team = row['Unnamed: 2_level_0_Tm']  # 球队
    except KeyError as e:
        raise ValueError(f"列名错误或缺失：{e}")

    # 处理缺失值和非数值数据，将其设置为0
    #errors='coerce' 将无效数据转换为 NaN
    #如果数据为缺失或无效（即 NaN），将其赋值为 0，避免计算时出现错误

    pts = pd.to_numeric(pts, errors='coerce') if pd.notna(pts) else 0
    trb = pd.to_numeric(trb, errors='coerce') if pd.notna(trb) else 0
    ast = pd.to_numeric(ast, errors='coerce') if pd.notna(ast) else 0
    fg_pct = pd.to_numeric(fg_pct, errors='coerce') if pd.notna(fg_pct) else 0
    three_pct = pd.to_numeric(three_pct, errors='coerce') if pd.notna(three_pct) else 0
    total_games = pd.to_numeric(total_games, errors='coerce') if pd.notna(total_games) else 0
    advanced_ws = pd.to_numeric(advanced_ws, errors='coerce') if pd.notna(advanced_ws) else 0

    # 统计权重定义
    weights = {
        'pts': 0.35,
        'trb': 0.15,
        'ast': 0.15,
        'fg_pct': 0.1,
        'three_pct': 0.1,
        'total_games': 0.25,
        'advanced_ws': 0.2 #胜利贡献值
    }

    # 正规化上限定义
    max_pts = 30
    max_trb = 12
    max_ast = 10
    max_fg_pct = 1
    max_three_pct = 1
    max_games = 82  # NBA赛季最多82场
    max_advanced_ws = 10  # 胜利贡献值的最大值假设

    # 计算正规化统计值
    normalized_pts = pts / max_pts
    normalized_trb = trb / max_trb
    normalized_ast = ast / max_ast
    normalized_fg_pct = fg_pct / max_fg_pct
    normalized_three_pct = three_pct / max_three_pct
    normalized_games = total_games / max_games
    normalized_advanced_ws = advanced_ws / max_advanced_ws

    # 计算总评分
    rating = (normalized_pts * weights['pts'] +
              normalized_trb * weights['trb'] +
              normalized_ast * weights['ast'] +
              normalized_fg_pct * weights['fg_pct'] +
              normalized_three_pct * weights['three_pct'] +
              normalized_games * weights['total_games'] +
              normalized_advanced_ws * weights['advanced_ws'])

    return rating
