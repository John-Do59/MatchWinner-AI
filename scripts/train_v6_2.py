import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score
import logging

# Config logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class V62TradingSystem:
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

    def kelly_criterion(self, p, odds, fraction=0.25, cap=0.015):
        """Calcule la mise Kelly fractionnée et plafonnée (1.5%)."""
        if odds <= 1 or p <= 0: return 0
        f_star = (p * odds - 1) / (odds - 1)
        if f_star <= 0: return 0
        stake = f_star * fraction
        return min(stake, cap)

    def run(self):
        # 1. SPLIT
        train_df = self.df[self.df['league.season'] < 2025]
        test_df = self.df[self.df['league.season'] == 2025]
        
        X_train, y_train = train_df[self.feature_cols], train_df['target']
        X_test, y_test = test_df[self.feature_cols], test_df['target']
        
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)
        
        # 2. MODEL & SIGMOID CALIBRATION
        logger.info("Training V6.2 (XGB + Sigmoid + Controlled Exploration)...")
        xgb_base = XGBClassifier(
            subsample=0.8, reg_lambda=2, reg_alpha=0, n_estimators=100, 
            max_depth=3, learning_rate=0.01, gamma=0.1, colsample_bytree=0.8,
            random_state=42, eval_metric='mlogloss'
        )
        
        calibrated_model = CalibratedClassifierCV(xgb_base, method='sigmoid', cv=3)
        calibrated_model.fit(X_train_sc, y_train)
        y_prob_raw = calibrated_model.predict_proba(X_test_sc)
        
        # 3. SHRINKAGE LÉGER (10%)
        market_probs = test_df[['prob_away', 'prob_draw', 'prob_home']].values
        y_prob_shrunk = market_probs + 0.1 * (y_prob_raw - market_probs)
        
        # 4. BACKTEST V6.2
        test_df = test_df.copy()
        test_df['p_home'] = y_prob_shrunk[:, 2]
        test_df['p_draw'] = y_prob_shrunk[:, 1]
        test_df['p_away'] = y_prob_shrunk[:, 0]
        
        bankroll = 100.0
        bets = []
        
        for idx, row in test_df.iterrows():
            # Evaluation des issues
            # Classes: 0:A, 1:D, 2:H
            ev_h = (row['p_home'] * row['AvgH']) - 1
            ev_d = (row['p_draw'] * row['AvgD']) - 1
            ev_a = (row['p_away'] * row['AvgA']) - 1
            
            evs = {'Home': ev_h, 'Draw': ev_d, 'Away': ev_a}
            side = max(evs, key=evs.get)
            
            # Paramètres de décision
            best_ev = evs[side]
            best_prob_shrunk = row[f'p_{side.lower()}']
            best_prob_raw = y_prob_raw[test_df.index.get_loc(idx), [0, 1, 2][list(evs.keys()).index(side)]]
            market_prob = row[f'prob_{side.lower()}']
            prob_gap = best_prob_raw - market_prob
            odd = row[f'Avg{side[0]}']
            
            # FILTRES V6.2 :
            # 1. EV > 2%
            # 2. Gap Proba >= 3% (Signal pur)
            # 3. Prob Shrunk >= 0.45 (Éviter les trop gros underdogs)
            # 4. Odd <= 4.0 (Variance contrôlée)
            if best_ev > 0.02 and prob_gap >= 0.03 and best_prob_shrunk >= 0.45 and odd <= 4.0:
                # Staking Kelly 0.25 Capped 1.5%
                stake_pct = self.kelly_criterion(best_prob_shrunk, odd, fraction=0.25, cap=0.015)
                
                if stake_pct > 0:
                    stake_units = bankroll * stake_pct
                    actual_map = {2: 'Home', 1: 'Draw', 0: 'Away'}
                    if side == actual_map[row['target']]:
                        profit = stake_units * (odd - 1)
                    else:
                        profit = -stake_units
                    
                    bankroll += profit
                    bets.append({
                        'Date': row['Date'], 'Side': side, 'Prob': best_prob_shrunk, 
                        'Gap': prob_gap, 'EV': best_ev, 'Odd': odd, 'Profit': profit
                    })
        
        # 5. REPORTING
        logger.info(f"\n--- V6.2 BACKTEST RESULTS (CONTROLLED EXPLORATION) ---")
        logger.info(f"Final Bankroll: {bankroll:.2f} units")
        logger.info(f"Total Bets: {len(bets)}")
        
        if len(bets) > 0:
            bets_df = pd.DataFrame(bets)
            profit_total = bankroll - 100.0
            
            win_rate = (len(bets_df[bets_df['Profit'] > 0]) / len(bets)) * 100
            avg_odd = bets_df['Odd'].mean()
            
            logger.info(f"Profit Net: {profit_total:.2f} units")
            logger.info(f"Win Rate: {win_rate:.1f}% (Cote moyenne: {avg_odd:.2f})")
            logger.info(f"Average Prob Gap: {bets_df['Gap'].mean():.4f}")
            
            # Analyse Distribution
            dist = bets_df['Side'].value_counts()
            logger.info(f"Distribution des paris :\n{dist}")
            
            # Estimation ROI
            roi_simple = (profit_total / len(bets)) * 100 if len(bets) > 0 else 0
            logger.info(f"ROI estimé (par pari): {roi_simple:.2f}%")

        # ML Metrics
        y_pred = np.argmax(y_prob_shrunk, axis=1)
        logger.info(f"\nML Metrics (Shrunk 10%):")
        logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"Log Loss: {log_loss(y_test, y_prob_shrunk):.4f}")

if __name__ == "__main__":
    system = V62TradingSystem()
    system.run()
