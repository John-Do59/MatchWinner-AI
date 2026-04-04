import pandas as pd
import numpy as np
import logging
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

class TradingService:
    """
    Cerveau (ML) : Encapsule la logique de V6.3 (Direct Alpha Engine).
    Calcule les probabilités calibrées, le Kelly stake et filtre les signaux.
    """
    def __init__(self, data_path="../Data/features/features_v4.csv"):
        self.data_path = data_path
        self.model = None
        self.scaler = None
        self.feature_cols = [
            'home_elo', 'away_elo', 'elo_diff', 'elo_x_xg',
            'sot_ratio_home', 'sot_ratio_away',
            'conv_rate_home', 'conv_rate_away',
            'rolling_shots_home', 'rolling_shots_away',
            'rolling_shots_conceded_home', 'rolling_shots_conceded_away',
            'market_home_x_shots', 'market_away_x_shots', 'market_home_x_def',
            'prob_home', 'prob_draw', 'prob_away'
        ]
        self._is_trained = False

    def _train_if_needed(self):
        if self._is_trained: return

        df = pd.read_csv(self.data_path)
        train_df = df[df['league.season'] < 2025].copy()
        
        X_train = train_df[self.feature_cols]
        y_train = train_df['target']
        
        self.scaler = StandardScaler()
        X_train_sc = self.scaler.fit_transform(X_train)
        
        xgb_base = XGBClassifier(
            subsample=0.8, reg_lambda=2, reg_alpha=0, n_estimators=100, 
            max_depth=3, learning_rate=0.01, gamma=0.1, colsample_bytree=0.8,
            random_state=42, eval_metric='mlogloss'
        )
        
        # Calibration Sigmoid
        self.model = CalibratedClassifierCV(xgb_base, method='sigmoid', cv=3)
        self.model.fit(X_train_sc, y_train)
        self._is_trained = True
        logger.info("✅ V6.3 Trading Model Loaded & Calibrated.")

    def kelly_criterion(self, p, odds, fraction=0.25, cap=0.01):
        if odds <= 1 or p <= 0: return 0
        f_star = (p * odds - 1) / (odds - 1)
        if f_star <= 0: return 0
        return min(f_star * fraction, cap)

    def scan_opportunities(self, limit: int = 10):
        """
        Scanne les matchs (ex: de la saison 2025) et retourne les opportunités selon les filtres V6.3.
        """
        try:
            self._train_if_needed()
            df = pd.read_csv(self.data_path)
            # On prend par exemple 2025
            df['Date'] = pd.to_datetime(df['Date'])
            test_df = df[df['league.season'] == 2025].copy()
            
            # En production on ne prendrait que les matchs "futurs" sans 'target' défini.
            # Pour le backend MVP, on simule des matchs "à venir" en prenant les derniers de 2025.
            test_df = test_df.sort_values('Date', ascending=False).head(50)
            
            X_test = test_df[self.feature_cols]
            X_test_sc = self.scaler.transform(X_test)
            y_prob = self.model.predict_proba(X_test_sc)
            
            test_df['p_home'] = y_prob[:, 2]
            test_df['p_draw'] = y_prob[:, 1]
            test_df['p_away'] = y_prob[:, 0]
            
            signals = []
            for idx, row in test_df.iterrows():
                ev_h = (row['p_home'] * row['AvgH']) - 1
                ev_d = (row['p_draw'] * row['AvgD']) - 1
                ev_a = (row['p_away'] * row['AvgA']) - 1
                
                evs = {'Home': ev_h, 'Draw': ev_d, 'Away': ev_a}
                side = max(evs, key=evs.get)
                
                p_model = row[f'p_{side.lower()}']
                p_market = row[f'prob_{side.lower()}']
                odd = row[f'Avg{side[0]}']
                gap = p_model - p_market
                
                # Filtres V6.3
                if gap >= 0.03 and odd <= 4.0 and p_model >= 0.40 and p_model >= p_market:
                    stake_pct = self.kelly_criterion(p_model, odd, fraction=0.25, cap=0.01)
                    if stake_pct >= 0.002:
                        signals.append({
                            "match_id": int(idx), # Utilisation de l'index CSV comme mock match_id pour le MVP
                            "home_team": row['HomeTeam'],
                            "away_team": row['AwayTeam'],
                            "date": row['Date'].isoformat(),
                            "side": side,
                            "p_model": round(float(p_model), 4),
                            "p_market": round(float(p_market), 4),
                            "odds": float(odd),
                            "ev": round(float(evs[side]), 4),
                            "stake_pct": round(float(stake_pct), 4)
                        })
            
            # Ne retourner que les N premiers (les plus frais)
            return signals[:limit]
        
        except Exception as e:
            logger.error(f"Erreur durant scan_opportunities: {str(e)}")
            return []

trading_service = TradingService()
