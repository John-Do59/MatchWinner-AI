import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
import logging

# Config logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class V4Trainer:
    def __init__(self, data_path="Data/features/features_v4.csv"):
        self.df = pd.read_csv(data_path)
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values(['league.season', 'Date'])
        
        # All columns for ML (V4 including interactions)
        self.feature_cols = [
            'home_elo', 'away_elo', 'elo_diff', 'elo_x_xg',
            'sot_ratio_home', 'sot_ratio_away',
            'conv_rate_home', 'conv_rate_away',
            'rolling_shots_home', 'rolling_shots_away',
            'rolling_shots_conceded_home', 'rolling_shots_conceded_away',
            'market_home_x_shots', 'market_away_x_shots', 'market_home_x_def',
            'prob_home', 'prob_draw', 'prob_away'
        ]

    def brier_score_multi(self, y_true, y_prob):
        y_true_one_hot = pd.get_dummies(y_true, dtype=int).values
        # Ensure all 3 classes (0,1,2) are present even if not in batch
        if y_true_one_hot.shape[1] < 3:
            full = np.zeros((len(y_true), 3))
            for i, c in enumerate(sorted(y_true.unique())):
                full[:, int(c)] = y_true_one_hot[:, i]
            y_true_one_hot = full
        return np.mean(np.sum((y_true_one_hot - y_prob)**2, axis=1))

    def run(self):
        # 1. SPLIT Chronologique
        train_df = self.df[self.df['league.season'] < 2025]
        test_df = self.df[self.df['league.season'] == 2025]
        
        X_train = train_df[self.feature_cols]
        y_train = train_df['target']
        X_test = test_df[self.feature_cols]
        y_test = test_df['target']
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 2. HYPERPARAMETER TUNING
        logger.info("Starting Hyperparameter Tuning (RandomizedSearchCV)...")
        param_dist = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 4, 5, 6],
            'learning_rate': [0.01, 0.03, 0.05, 0.1],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.9],
            'gamma': [0, 0.1, 0.2],
            'reg_alpha': [0, 0.1, 0.5],
            'reg_lambda': [1, 1.5, 2]
        }
        
        xgb = XGBClassifier(eval_metric='mlogloss', random_state=42)
        # Use TimeSeriesSplit for chronological CV
        tscv = TimeSeriesSplit(n_splits=3)
        
        random_search = RandomizedSearchCV(
            xgb, param_distributions=param_dist, n_iter=20, 
            scoring='neg_log_loss', cv=tscv, verbose=1, random_state=42, n_jobs=-1
        )
        
        random_search.fit(X_train_scaled, y_train)
        best_xgb = random_search.best_estimator_
        logger.info(f"Best Params: {random_search.best_params_}")
        
        # 3. CALIBRATION (ISOTONIC)
        logger.info("Starting Calibration (Isotonic)...")
        calibrated_model = CalibratedClassifierCV(best_xgb, method='isotonic', cv=tscv)
        calibrated_model.fit(X_train_scaled, y_train)
        
        # 4. EVALUATION
        y_pred = calibrated_model.predict(X_test_scaled)
        y_prob = calibrated_model.predict_proba(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        ll = log_loss(y_test, y_prob)
        bs = self.brier_score_multi(y_test, y_prob)
        
        logger.info(f"V4 Final Results (Calibrated): Accuracy={acc:.4f}, LogLoss={ll:.4f}, Brier={bs:.4f}")
        
        # 5. EV ANALYSIS (BACKTEST 2025)
        # Probabilités du modèle vs Probabilités implicites du marché
        # Classes: 0:Away, 1:Draw, 2:Home
        # On a besoin des cotes décimales AvgH/D/A
        test_df = test_df.copy()
        test_df['model_prob_home'] = y_prob[:, 2]
        test_df['model_prob_draw'] = y_prob[:, 1]
        test_df['model_prob_away'] = y_prob[:, 0]
        
        # EV = P * Odds - 1
        test_df['ev_home'] = test_df['model_prob_home'] * test_df['AvgH'] - 1
        test_df['ev_draw'] = test_df['model_prob_draw'] * test_df['AvgD'] - 1
        test_df['ev_away'] = test_df['model_prob_away'] * test_df['AvgA'] - 1
        
        # Simulation d'une stratégie simple : Miser sur l'EV max si EV > 0.05 (5% edge)
        bets = []
        profits = []
        for _, row in test_df.iterrows():
            evs = {'Home': row['ev_home'], 'Draw': row['ev_draw'], 'Away': row['ev_away']}
            best_side = max(evs, key=evs.get)
            best_ev = evs[best_side]
            
            if best_ev > 0.05:
                # We bet 1 unit
                bets.append(best_side)
                # Check outcome
                # result: 2=H, 1=D, 0=A
                actual_map = {2: 'Home', 1: 'Draw', 0: 'Away'}
                actual = actual_map[row['target']]
                
                if best_side == actual:
                    # Win: Profit = Odds - 1
                    odd_map = {'Home': row['AvgH'], 'Draw': row['AvgD'], 'Away': row['AvgA']}
                    profits.append(odd_map[best_side] - 1)
                else:
                    # Loss: Profit = -1
                    profits.append(-1)
        
        if profits:
            total_profit = sum(profits)
            roi = total_profit / len(profits)
            logger.info(f"BACKTEST 2025 (Strategy EV > 0.05):")
            logger.info(f"Total Bets: {len(profits)} | Profit: {total_profit:.2f} units | ROI: {roi*100:.2f}%")
        else:
            logger.info("No value bets (EV > 0.05) found in 2025 test set.")
            
        return calibrated_model

if __name__ == "__main__":
    trainer = V4Trainer()
    trainer.run()
