import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Configuration logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Ligue1Elo:
    def __init__(self, k_factor=32, home_advantage=100):
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.ratings = {}

    def get_rating(self, team_name):
        return self.ratings.get(team_name, 1500)

    def compute_expected(self, r_h, r_a):
        diff = (r_h + self.home_advantage) - r_a
        return 1 / (1 + 10**( -diff / 400))

    def update_ratings(self, home_team, away_team, result_str):
        r_h = self.get_rating(home_team)
        r_a = self.get_rating(away_team)
        expected_h = self.compute_expected(r_h, r_a)
        
        if result_str == 'H': s_h = 1.0
        elif result_str == 'D': s_h = 0.5
        else: s_h = 0.0
            
        update = self.k_factor * (s_h - expected_h)
        self.ratings[home_team] = r_h + update
        self.ratings[away_team] = r_a - update

class ProcessorV4:
    def __init__(self, input_path="Data/dataset/completed_match_dataset3.csv"):
        self.input_path = Path(input_path)
        self.output_dir = Path("Data/features")
        self.output_dir.mkdir(exist_ok=True)
        self.elo_system = Ligue1Elo()

    def load_and_clean(self):
        df = pd.read_csv(self.input_path)
        df['Date'] = pd.to_datetime(df['Date'])
        # Sort by Date to ensure rolling is chronological
        df = df.sort_values('Date')
        
        # Filtre matches non joués
        df = df.dropna(subset=['HomeScore', 'AwayScore', 'AvgH', 'AvgD', 'AvgA'])
        
        # Encode Target: Away=0, Draw=1, Home=2
        res_map = {'A': 0, 'D': 1, 'H': 2}
        df['target'] = df['Result'].map(res_map)
        
        logger.info(f"Loaded {len(df)} matches. Starting V4 Analysis.")
        return df

    def process(self):
        df = self.load_and_clean()
        
        # 1. Market Features (Implied Probabilities)
        df['prob_h_raw'] = 1 / df['AvgH']
        df['prob_d_raw'] = 1 / df['AvgD']
        df['prob_a_raw'] = 1 / df['AvgA']
        
        total = df['prob_h_raw'] + df['prob_d_raw'] + df['prob_a_raw']
        df['prob_home'] = df['prob_h_raw'] / total
        df['prob_draw'] = df['prob_d_raw'] / total
        df['prob_away'] = df['prob_a_raw'] / total
        
        # 2. Rolling Features (5 matches, shift(1) anti-leakage)
        home_cols = ['Date', 'HomeTeam', 'HomeScore', 'AwayScore', 'HomeShot', 'HomeShotTarget', 'AwayShot']
        away_cols = ['Date', 'AwayTeam', 'AwayScore', 'HomeScore', 'AwayShot', 'AwayShotTarget', 'HomeShot']
        
        h_df = df[home_cols].rename(columns={
            'HomeTeam': 'team', 'HomeScore': 'goals', 'AwayScore': 'conceded', 
            'HomeShot': 'shots', 'HomeShotTarget': 'target_shots', 'AwayShot': 'shots_conceded'})
        a_df = df[away_cols].rename(columns={
            'AwayTeam': 'team', 'AwayScore': 'goals', 'HomeScore': 'conceded', 
            'AwayShot': 'shots', 'AwayShotTarget': 'target_shots', 'HomeShot': 'shots_conceded'})
        
        long_df = pd.concat([h_df, a_df]).sort_values(['team', 'Date'])
        rolling = long_df.groupby('team').shift(1).rolling(5)
        
        long_df['rolling_goals'] = rolling['goals'].mean()
        long_df['rolling_conceded'] = rolling['conceded'].mean()
        long_df['rolling_shots'] = rolling['shots'].mean()
        long_df['rolling_target_shots'] = rolling['target_shots'].mean()
        long_df['rolling_shots_conceded'] = rolling['shots_conceded'].mean()
        
        long_df['sot_ratio'] = long_df['rolling_target_shots'] / (long_df['rolling_shots'] + 1e-6)
        long_df['conv_rate'] = long_df['rolling_goals'] / (long_df['rolling_target_shots'] + 1e-6)
        
        # Merge back
        df = df.merge(long_df[['Date', 'team', 'rolling_goals', 'rolling_conceded', 'rolling_shots', 
                              'rolling_target_shots', 'rolling_shots_conceded', 'sot_ratio', 'conv_rate']], 
                     left_on=['Date', 'HomeTeam'], right_on=['Date', 'team'], suffixes=('', '_home')).drop(columns=['team'])
        df = df.merge(long_df[['Date', 'team', 'rolling_goals', 'rolling_conceded', 'rolling_shots', 
                              'rolling_target_shots', 'rolling_shots_conceded', 'sot_ratio', 'conv_rate']], 
                     left_on=['Date', 'AwayTeam'], right_on=['Date', 'team'], suffixes=('_home', '_away')).drop(columns=['team'])

        # 3. Elo Update
        elo_diffs, home_elos, away_elos = [], [], []
        for _, match in df.iterrows():
            h_team, a_team = match['HomeTeam'], match['AwayTeam']
            h_elo, a_elo = self.elo_system.get_rating(h_team), self.elo_system.get_rating(a_team)
            home_elos.append(h_elo); away_elos.append(a_elo); elo_diffs.append(h_elo - a_elo)
            self.elo_system.update_ratings(h_team, a_team, match['Result'])
            
        df['home_elo'], df['away_elo'], df['elo_diff'] = home_elos, away_elos, elo_diffs
        
        # 4. INTERACTIONS V4
        # Elo x xG Proxy
        df['diff_goals_proxy'] = df['rolling_goals_home'] - df['rolling_goals_away']
        df['elo_x_xg'] = df['elo_diff'] * df['diff_goals_proxy']
        
        # Market Overconfidence detection
        df['market_home_x_shots'] = df['prob_home'] * df['rolling_shots_home']
        df['market_away_x_shots'] = df['prob_away'] * df['rolling_shots_away']
        
        # Market vs Defensive Pressure
        df['market_home_x_def'] = df['prob_home'] * df['rolling_shots_conceded_home'] # Elevé = Match favori alors que défense subit beaucoup
        
        # Final Save
        df = df.dropna()
        cols_to_save = [
            'Date', 'HomeTeam', 'AwayTeam', 'target',
            'home_elo', 'away_elo', 'elo_diff', 'elo_x_xg',
            'sot_ratio_home', 'sot_ratio_away',
            'conv_rate_home', 'conv_rate_away',
            'rolling_shots_home', 'rolling_shots_away',
            'rolling_shots_conceded_home', 'rolling_shots_conceded_away',
            'market_home_x_shots', 'market_away_x_shots', 'market_home_x_def',
            'prob_home', 'prob_draw', 'prob_away', 
            'AvgH', 'AvgD', 'AvgA', 'league.season' # Avg Cotes pour EV calculation
        ]
        df[cols_to_save].to_csv(self.output_dir / "features_v4.csv", index=False)
        logger.info(f"V4 Features ready. Total: {len(df)} matches.")

if __name__ == "__main__":
    processor = ProcessorV4()
    processor.process()
