import json
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime

# Configuration du logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Ligue1Elo:
    """Système de classement Elo adapté au football."""
    def __init__(self, k_factor=32, home_advantage=100):
        self.k_factor = k_factor
        self.home_advantage = home_advantage
        self.ratings = {}  # club_id -> rating

    def get_rating(self, club_id):
        return self.ratings.get(club_id, 1500)

    def compute_expected(self, rating_h, rating_a):
        # On ajoute l'avantage domicile au rating H pour le calcul de probabilité
        diff = (rating_h + self.home_advantage) - rating_a
        return 1 / (1 + 10**( -diff / 400))

    def update_ratings(self, home_id, away_id, result):
        """
        result: 2 for Home Win, 1 for Draw, 0 for Away Win
        """
        r_h = self.get_rating(home_id)
        r_a = self.get_rating(away_id)
        
        expected_h = self.compute_expected(r_h, r_a)
        
        if result == 2: s_h = 1.0
        elif result == 1: s_h = 0.5
        else: s_h = 0.0
            
        update = self.k_factor * (s_h - expected_h)
        self.ratings[home_id] = r_h + update
        self.ratings[away_id] = r_a - update
        return update

class AdvancedLigue1Processor:
    def __init__(self, raw_base_path: str = "Data/raw", processed_base_path: str = "Data/processed"):
        self.raw_base_path = Path(raw_base_path)
        self.processed_base_path = Path(processed_base_path)
        self.processed_base_path.mkdir(parents=True, exist_ok=True)
        
        dates = [d.name for d in self.raw_base_path.iterdir() if d.is_dir() and "-" in d.name]
        self.latest_date = sorted(dates)[-1]
        self.data_dir = self.raw_base_path / self.latest_date
        
        self.alpha = 0.6  # Facteur pondération exponentielle (User choice)
        self.elo_system = Ligue1Elo()

    def get_match_xg(self, match_id):
        """Récupère les xG réels d'un match via son fichier detail."""
        path = self.data_dir / "match_details" / f"{match_id}.json"
        try:
            with open(path, "r") as f:
                data = json.load(f)
                return (data['home']['stats']['expectedGoals'], 
                        data['away']['stats']['expectedGoals'])
        except:
            return (0.0, 0.0)

    def compute_weighted_mean(self, series):
        if len(series) == 0: return 0.0
        # Les poids sont décroissants : le plus récent en premier
        # Mais series[-5:] est chronologique (ancien -> récent)
        # On veut récent(i=last) avec poids alpha**0, ancien(i=first) avec poids alpha**(n-1)
        n = len(series)
        weights = np.array([self.alpha**(n-1-i) for i in range(n)])
        return np.average(series, weights=weights)

    def process(self):
        matches_dir = self.data_dir / "matches"
        all_matches = []
        for file in sorted(matches_dir.glob("gw_*.json")):
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
                all_matches.extend(data.get("matches", []))
        
        df = pd.json_normalize(all_matches)
        rename_cols = {
            "gameWeekNumber": "gw",
            "date": "match_date",
            "matchId": "match_id",
            "home.clubId": "home_id",
            "home.score": "home_score",
            "away.clubId": "away_id",
            "away.score": "away_score"
        }
        df = df[rename_cols.keys()].rename(columns=rename_cols)
        df['match_date'] = pd.to_datetime(df['match_date'])
        df = df.sort_values(['match_date', 'gw'])
        
        # Filtrer les matchs non joués (Scores NaN)
        df = df.dropna(subset=['home_score', 'away_score'])
        
        df['result'] = 1
        df.loc[df['home_score'] > df['away_score'], 'result'] = 2
        df.loc[df['home_score'] < df['away_score'], 'result'] = 0
        
        logger.info(f"Generating features for {len(df)} matches...")
        
        history = {club_id: {'pts': [], 'xg': [], 'xga': [], 'home_pts': [], 'away_pts': [], 'home_xg': [], 'away_xg': []} 
                  for club_id in pd.concat([df['home_id'], df['away_id']]).unique()}
        
        new_rows = []
        
        for _, match in df.iterrows():
            h_id, a_id = match['home_id'], match['away_id']
            m_id = match['match_id']
            
            # Real xG from match_details
            h_real_xg, a_real_xg = self.get_match_xg(m_id)
            
            # Features BEFORE update
            row = {
                'match_id': m_id,
                'home_elo': self.elo_system.get_rating(h_id),
                'away_elo': self.elo_system.get_rating(a_id),
                'elo_diff': self.elo_system.get_rating(h_id) - self.elo_system.get_rating(a_id),
                # Forme Globale
                'home_form_exp': self.compute_weighted_mean(history[h_id]['pts'][-5:]),
                'away_form_exp': self.compute_weighted_mean(history[a_id]['pts'][-5:]),
                # Home/Away spécifique
                'home_form_at_home': self.compute_weighted_mean(history[h_id]['home_pts'][-5:]),
                'away_form_on_road': self.compute_weighted_mean(history[a_id]['away_pts'][-5:]),
                # Rolling xG/xGA
                'home_rolling_xg': self.compute_weighted_mean(history[h_id]['xg'][-5:]),
                'home_rolling_xga': self.compute_weighted_mean(history[h_id]['xga'][-5:]),
                'away_rolling_xg': self.compute_weighted_mean(history[a_id]['xg'][-5:]),
                'away_rolling_xga': self.compute_weighted_mean(history[a_id]['xga'][-5:])
            }
            new_rows.append(row)
            
            # Updates AFTER match
            self.elo_system.update_ratings(h_id, a_id, match['result'])
            
            h_pts = 3 if match['result'] == 2 else (1 if match['result'] == 1 else 0)
            a_pts = 3 if match['result'] == 0 else (1 if match['result'] == 1 else 0)
            
            history[h_id]['pts'].append(h_pts)
            history[a_id]['pts'].append(a_pts)
            history[h_id]['home_pts'].append(h_pts)
            history[a_id]['away_pts'].append(a_pts)
            
            history[h_id]['xg'].append(h_real_xg)
            history[h_id]['xga'].append(a_real_xg)
            history[a_id]['xg'].append(a_real_xg)
            history[a_id]['xga'].append(h_real_xg)

        df_features = pd.DataFrame(new_rows)
        df_final = pd.concat([df.reset_index(drop=True), df_features.drop(columns=['match_id']).reset_index(drop=True)], axis=1)
        
        # Différentiels
        df_final['diff_form_exp'] = df_final['home_form_exp'] - df_final['away_form_exp']
        df_final['diff_rolling_xg'] = df_final['home_rolling_xg'] - df_final['away_rolling_xg']
        df_final['diff_rolling_xga'] = df_final['home_rolling_xga'] - df_final['away_rolling_xga']
        
        # Export final
        Path("Data/features").mkdir(exist_ok=True)
        feature_cols = [
            'gw', 'home_elo', 'away_elo', 'elo_diff',
            'home_form_exp', 'away_form_exp', 'home_form_at_home', 'away_form_on_road',
            'home_rolling_xg', 'home_rolling_xga', 'away_rolling_xg', 'away_rolling_xga',
            'diff_form_exp', 'diff_rolling_xg', 'diff_rolling_xga', 'result'
        ]
        df_final[feature_cols].dropna().to_csv("Data/features/features_v2.csv", index=False)
        logger.info(f"Processed {len(df_final)} matches. Features V2 saved.")

if __name__ == "__main__":
    processor = AdvancedLigue1Processor()
    processor.process()
