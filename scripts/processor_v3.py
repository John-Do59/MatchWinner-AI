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

class ProcessorV3:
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
        
        logger.info(f"Loaded {len(df)} played matches with valid odds.")
        return df

    def process(self):
        df = self.load_and_clean()
        
        # 1. Market Features (Implied Probabilities)
        # 1/Odds
        df['prob_h_raw'] = 1 / df['AvgH']
        df['prob_d_raw'] = 1 / df['AvgD']
        df['prob_a_raw'] = 1 / df['AvgA']
        
        # Normalization (remove overround)
        total = df['prob_h_raw'] + df['prob_d_raw'] + df['prob_a_raw']
        df['prob_home'] = df['prob_h_raw'] / total
        df['prob_draw'] = df['prob_d_raw'] / total
        df['prob_away'] = df['prob_a_raw'] / total
        
        # 2. Rolling Features (5 matches, shift(1) to avoid leakage)
        # On doit calculer les stats par équipe quel que soit le rôle (Home or Away)
        
        # Create long format with all team stats
        home_cols = ['Date', 'HomeTeam', 'HomeScore', 'AwayScore', 'HomeShot', 'HomeShotTarget', 'AwayShot']
        away_cols = ['Date', 'AwayTeam', 'AwayScore', 'HomeScore', 'AwayShot', 'AwayShotTarget', 'HomeShot']
        
        h_df = df[home_cols].rename(columns={
            'HomeTeam': 'team', 'HomeScore': 'goals', 'AwayScore': 'conceded', 
            'HomeShot': 'shots', 'HomeShotTarget': 'target_shots', 'AwayShot': 'shots_conceded'})
        a_df = df[away_cols].rename(columns={
            'AwayTeam': 'team', 'AwayScore': 'goals', 'HomeScore': 'conceded', 
            'AwayShot': 'shots', 'AwayShotTarget': 'target_shots', 'HomeShot': 'shots_conceded'})
        
        long_df = pd.concat([h_df, a_df]).sort_values(['team', 'Date'])
        
        # Define rolling with shift(1)
        rolling = long_df.groupby('team').shift(1).rolling(5)
        
        long_df['rolling_goals'] = rolling['goals'].mean()
        long_df['rolling_conceded'] = rolling['conceded'].mean()
        long_df['rolling_shots'] = rolling['shots'].mean()
        long_df['rolling_target_shots'] = rolling['target_shots'].mean()
        long_df['rolling_shots_conceded'] = rolling['shots_conceded'].mean()
        
        # ratios
        long_df['shots_on_target_ratio'] = long_df['rolling_target_shots'] / (long_df['rolling_shots'] + 1e-6)
        long_df['conversion_rate'] = long_df['rolling_goals'] / (long_df['rolling_target_shots'] + 1e-6)
        
        # Merge back to original df
        df = df.merge(long_df[['Date', 'team', 'rolling_goals', 'rolling_conceded', 'rolling_shots', 
                              'rolling_target_shots', 'rolling_shots_conceded', 'shots_on_target_ratio', 'conversion_rate']], 
                     left_on=['Date', 'HomeTeam'], right_on=['Date', 'team'], suffixes=('', '_home')).drop(columns=['team'])
        
        df = df.merge(long_df[['Date', 'team', 'rolling_goals', 'rolling_conceded', 'rolling_shots', 
                              'rolling_target_shots', 'rolling_shots_conceded', 'shots_on_target_ratio', 'conversion_rate']], 
                     left_on=['Date', 'AwayTeam'], right_on=['Date', 'team'], suffixes=('_home', '_away')).drop(columns=['team'])

        # 3. Elo System (Dynamic)
        elo_diffs = []
        home_elos = []
        away_elos = []
        
        for _, match in df.iterrows():
            h_team, a_team = match['HomeTeam'], match['AwayTeam']
            h_elo = self.elo_system.get_rating(h_team)
            a_elo = self.elo_system.get_rating(a_team)
            
            home_elos.append(h_elo)
            away_elos.append(a_elo)
            elo_diffs.append(h_elo - a_elo)
            
            # Update AFTER match for the next one
            self.elo_system.update_ratings(h_team, a_team, match['Result'])
            
        df['home_elo'] = home_elos
        df['away_elo'] = away_elos
        df['elo_diff'] = elo_diffs
        
        # Final Clean
        df = df.dropna()
        
        # diff features
        df['diff_rolling_xg_proxy'] = df['rolling_goals_home'] - df['rolling_goals_away'] # Proxy goals car pas de xG historique complet
        df['diff_rolling_shots'] = df['rolling_shots_home'] - df['rolling_shots_away']
        df['diff_shots_on_target'] = df['rolling_target_shots_home'] - df['rolling_target_shots_away']
        df['diff_defensive_pressure'] = df['rolling_shots_conceded_home'] - df['rolling_shots_conceded_away']
        
        cols_to_save = [
            'Date', 'HomeTeam', 'AwayTeam', 'target',
            'home_elo', 'away_elo', 'elo_diff',
            'rolling_goals_home', 'rolling_goals_away',
            'rolling_shots_home', 'rolling_shots_away',
            'shots_on_target_ratio_home', 'shots_on_target_ratio_away',
            'conversion_rate_home', 'conversion_rate_away',
            'rolling_shots_conceded_home', 'rolling_shots_conceded_away',
            'diff_rolling_shots', 'diff_shots_on_target', 'diff_defensive_pressure',
            'prob_home', 'prob_draw', 'prob_away', 'league.season'
        ]
        
        df[cols_to_save].to_csv(self.output_dir / "features_v3.csv", index=False)
        logger.info(f"V3 features saved to {self.output_dir / 'features_v3.csv'}. Total rows: {len(df)}")

if __name__ == "__main__":
    processor = ProcessorV3()
    processor.process()
