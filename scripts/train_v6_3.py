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

class V63DirectTradingSystem:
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

    def kelly_criterion(self, p, odds, fraction=0.25, cap=0.01):
        """Calcule la mise Kelly fractionnée (0.25) et plafonnée (1%)."""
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
        logger.info("Training V6.3 (XGB + Sigmoid + Direct Alpha Engine)...")
        xgb_base = XGBClassifier(
            subsample=0.8, reg_lambda=2, reg_alpha=0, n_estimators=100, 
            max_depth=3, learning_rate=0.01, gamma=0.1, colsample_bytree=0.8,
            random_state=42, eval_metric='mlogloss'
        )
        
        # Calibration Sigmoid (Robustesse)
        cal_model = CalibratedClassifierCV(xgb_base, method='sigmoid', cv=3)
        cal_model.fit(X_train_sc, y_train)
        y_prob = cal_model.predict_proba(X_test_sc)
        
        # 3. BACKTEST V6.3 (DIRECT ACTION)
        test_df = test_df.copy()
        test_df['p_home'] = y_prob[:, 2]
        test_df['p_draw'] = y_prob[:, 1]
        test_df['p_away'] = y_prob[:, 0]
        
        bankroll = 100.0
        bets = []
        
        for idx, row in test_df.iterrows():
            # Issue avec le plus gros EV
            ev_h = (row['p_home'] * row['AvgH']) - 1
            ev_d = (row['p_draw'] * row['AvgD']) - 1
            ev_a = (row['p_away'] * row['AvgA']) - 1
            
            evs = {'Home': ev_h, 'Draw': ev_d, 'Away': ev_a}
            side = max(evs, key=evs.get)
            
            p_model = row[f'p_{side.lower()}']
            p_market = row[f'prob_{side.lower()}']
            odd = row[f'Avg{side[0]}']
            gap = p_model - p_market
            
            # FILTRES V6.3 :
            # 1. Gap Proba >= 3% (Signal fort)
            # 2. Odds <= 4.0 (Variance contrôlée)
            # 3. Prob Modèle >= 40% (Éviter long shots)
            # 4. Cohérence : p_model >= p_market
            if gap >= 0.03 and odd <= 4.0 and p_model >= 0.40 and p_model >= p_market:
                # Staking Kelly 0.25 Capped 1%
                stake_pct = self.kelly_criterion(p_model, odd, fraction=0.25, cap=0.01)
                
                # Seuil de mise minimal 0.2%
                if stake_pct >= 0.002:
                    stake_units = bankroll * stake_pct
                    actual_map = {2: 'Home', 1: 'Draw', 0: 'Away'}
                    if side == actual_map[row['target']]:
                        profit = stake_units * (odd - 1)
                    else:
                        profit = -stake_units
                    
                    bankroll += profit
                    bets.append({'Side': side, 'Prob': p_model, 'Gap': gap, 'Odd': odd, 'Profit': profit})
        
        # 4. REPORTING
        logger.info(f"\n--- V6.3 BACKTEST RESULTS (DIRECT ALPHA ENGINE) ---")
        logger.info(f"Final Bankroll: {bankroll:.2f} units")
        logger.info(f"Total Bets: {len(bets)}")
        
        if len(bets) > 0:
            bets_df = pd.DataFrame(bets)
            profit_net = bankroll - 100.0
            win_rate = (len(bets_df[bets_df['Profit'] > 0]) / len(bets)) * 100
            avg_prob = bets_df['Prob'].mean()
            
            logger.info(f"Profit Net: {profit_net:.2f} units")
            logger.info(f"Win Rate: {win_rate:.1f}% | Prob Moyenne: {avg_prob:.2f}")
            logger.info(f"Average Profit Gap: {bets_df['Gap'].mean():.4f}")
            
            # ROI simple (Profit/Mise unitaire cumulée)
            # On a un cap à 1%, donc en gros ~30-50 unités misées au total
            logger.info(f"ROI estimé : {(profit_net/len(bets)*100):.2f}%")
            
            # Distribution
            logger.info(f"Distribution des paris :\n{bets_df['Side'].value_counts()}")

        # ML Metrics
        y_pred = np.argmax(y_prob, axis=1)
        logger.info(f"\nML Metrics (Pure Sigmoid):")
        logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"Log Loss: {log_loss(y_test, y_prob):.4f}")

if __name__ == "__main__":
    system = V63DirectTradingSystem()
    system.run()
