import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
import logging

# Config logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class V5TradingSystem:
    def __init__(self, data_path="Data/features/features_v4.csv"):
        self.df = pd.read_csv(data_path)
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values(['league.season', 'Date'])
        
        self.feature_cols = [
            'home_elo', 'away_elo', 'elo_diff', 'elo_x_xg',
            'sot_ratio_home', 'sot_ratio_away',
            'conv_rate_home', 'conv_rate_away',
            'rolling_shots_home', 'rolling_shots_away',
            'rolling_shots_conceded_home', 'rolling_shots_conceded_away',
            'market_home_x_shots', 'market_away_x_shots', 'market_home_x_def',
            'prob_home', 'prob_draw', 'prob_away'
        ]

    def kelly_criterion(self, p, odds, fraction=0.25):
        """Calcule la mise Kelly avec une fraction (0.25 par défaut)."""
        if odds <= 1 or p <= 0: return 0
        f_star = (p * odds - 1) / (odds - 1)
        return max(0, f_star * fraction)

    def run(self):
        # 1. SPLIT
        train_df = self.df[self.df['league.season'] < 2025]
        test_df = self.df[self.df['league.season'] == 2025]
        
        X_train, y_train = train_df[self.feature_cols], train_df['target']
        X_test, y_test = test_df[self.feature_cols], test_df['target']
        
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)
        
        # 2. MODELS & CALLIBRATION
        # Best XGB V4
        xgb_base = XGBClassifier(
            subsample=0.8, reg_lambda=2, reg_alpha=0, n_estimators=100, 
            max_depth=3, learning_rate=0.01, gamma=0.1, colsample_bytree=0.8,
            random_state=42, eval_metric='mlogloss'
        )
        
        lr_base = LogisticRegression(max_iter=1000, random_state=42)
        
        # Calibration (Isotonic based on V4 results, but testing stability)
        logger.info("Training and Calibrating Models (XGB & LogReg)...")
        # On utilise une calibration croisée interne sur le train set
        cal_xgb = CalibratedClassifierCV(xgb_base, method='isotonic', cv=3)
        cal_lr = CalibratedClassifierCV(lr_base, method='sigmoid', cv=3) # LR est déjà plus "linéaire", sigmoid suffit souvent
        
        cal_xgb.fit(X_train_sc, y_train)
        cal_lr.fit(X_train_sc, y_train)
        
        # 3. ENSEMBLE PREDICTIONS (70/30)
        p_xgb = cal_xgb.predict_proba(X_test_sc)
        p_lr = cal_lr.predict_proba(X_test_sc)
        
        p_final = 0.7 * p_xgb + 0.3 * p_lr
        
        # 4. STRATEGY ANALYSIS
        test_df = test_df.copy()
        test_df['p_home'] = p_final[:, 2]
        test_df['p_draw'] = p_final[:, 1]
        test_df['p_away'] = p_final[:, 0]
        
        thresholds = [0.05, 0.08, 0.10, 0.12, 0.15]
        results_summary = []
        
        for thresh in thresholds:
            bankroll = 100.0
            history = []
            bets_count = 0
            wins = 0
            
            for _, row in test_df.iterrows():
                # Calcul EV pour chaque issue
                # Classes: 0:A, 1:D, 2:H
                ev_h = (row['p_home'] * row['AvgH']) - 1
                ev_d = (row['p_draw'] * row['AvgD']) - 1
                ev_a = (row['p_away'] * row['AvgA']) - 1
                
                evs = {'Home': ev_h, 'Draw': ev_d, 'Away': ev_a}
                side = max(evs, key=evs.get)
                ev = evs[side]
                
                if ev > thresh:
                    # Staking fractional Kelly
                    p_win = row[f'p_{side.lower()}']
                    odd = row[f'Avg{side[0]}']
                    stake_pct = self.kelly_criterion(p_win, odd, fraction=0.25)
                    stake_units = bankroll * stake_pct
                    
                    # Limite de sécurité (max 5 unités par match)
                    stake_units = min(stake_units, 5.0)
                    
                    if stake_units > 0:
                        bets_count += 1
                        actual_map = {2: 'Home', 1: 'Draw', 0: 'Away'}
                        if side == actual_map[row['target']]:
                            profit = stake_units * (odd - 1)
                            wins += 1
                        else:
                            profit = -stake_units
                        
                        bankroll += profit
                        history.append(bankroll)
            
            roi = (bankroll - 100.0) / (sum(history) / len(history) if history else 1) # Yield approx
            final_profit = bankroll - 100.0
            
            results_summary.append({
                'Seuil EV': f"{thresh*100}%",
                'Bets': bets_count,
                'WinRate': f"{(wins/bets_count*100):.1f}%" if bets_count > 0 else "0%",
                'Final Profit': f"{final_profit:.2f}",
                'ROI (Est)': f"{(final_profit/bets_count*100 if bets_count > 0 else 0):.2f}%"
            })
            
        logger.info("\nV5 BACKTEST RESULTS (Simulation Bankroll 100 units):")
        summary_df = pd.DataFrame(results_summary)
        print(summary_df.to_string(index=False))
        
        # Best model stats
        y_pred = np.argmax(p_final, axis=1)
        logger.info(f"\nFinal Ensemble Metrics (Test 2025):")
        logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"Log Loss: {log_loss(y_test, p_final):.4f}")

if __name__ == "__main__":
    trading_sys = V5TradingSystem()
    trading_sys.run()
