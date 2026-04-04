import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, log_loss, brier_score_loss
import logging

# Config logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class V3Trainer:
    def __init__(self, data_path="Data/features/features_v3.csv"):
        self.df = pd.read_csv(data_path)
        # Tri par saison et date pour être sûr
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values(['league.season', 'Date'])
        
        # Features definition
        self.pure_features = [
            'home_elo', 'away_elo', 'elo_diff',
            'rolling_goals_home', 'rolling_goals_away',
            'rolling_shots_home', 'rolling_shots_away',
            'rolling_shots_conceded_home', 'rolling_shots_conceded_away',
            'shots_on_target_ratio_home', 'shots_on_target_ratio_away',
            'conversion_rate_home', 'conversion_rate_away',
            'diff_rolling_shots', 'diff_shots_on_target', 'diff_defensive_pressure'
        ]
        self.market_features = ['prob_home', 'prob_draw', 'prob_away']

    def brier_score_multi(self, y_true, y_prob):
        """Calcule le Brier Score pour multiclasse (0-1-2)."""
        # y_true (n_samples,)
        # y_prob (n_samples, 3)
        y_true_one_hot = pd.get_dummies(y_true).values
        return np.mean(np.sum((y_true_one_hot - y_prob)**2, axis=1))

    def split_data(self):
        # Train: 2022, 2023, 2024
        # Test: 2025
        train_df = self.df[self.df['league.season'] < 2025]
        test_df = self.df[self.df['league.season'] == 2025]
        
        logger.info(f"Split: Train={len(train_df)} (2022-24), Test={len(test_df)} (2025)")
        return train_df, test_df

    def train_step(self, train_df, test_df, features, name):
        X_train = train_df[features]
        y_train = train_df['target']
        X_test = test_df[features]
        y_test = test_df['target']
        
        # Scaling (including probabilities if present, per user request)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = XGBClassifier(
            n_estimators=200, 
            learning_rate=0.03, 
            max_depth=4,
            random_state=42, 
            eval_metric='mlogloss'
        )
        
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        ll = log_loss(y_test, y_prob)
        bs = self.brier_score_multi(y_test, y_prob)
        
        logger.info(f"--- {name} Results ---")
        logger.info(f"Accuracy: {acc:.4f} | Log Loss: {ll:.4f} | Brier Score: {bs:.4f}")
        
        return {
            'accuracy': acc, 'log_loss': ll, 'brier_score': bs, 
            'y_prob': y_prob, 'model': model, 'feature_names': features
        }

    def run(self):
        train_df, test_df = self.split_data()
        
        # Step 1: Modèle Pur
        res_pure = self.train_step(train_df, test_df, self.pure_features, "STEP 1: MODÈLE PUR (Stats/Elo)")
        
        # Step 2: Modèle Hybride (+ Market)
        res_hybrid = self.train_step(train_df, test_df, self.pure_features + self.market_features, "STEP 2: MODÈLE HYBRIDE (+ Market)")
        
        # GAP ANALYSIS (Step 2 vs Market)
        # Test DF contains prob_home, prob_draw, prob_away
        test_market_probs = test_df[['prob_away', 'prob_draw', 'prob_home']].values # Ordre classes 0,1,2
        model_probs = res_hybrid['y_prob']
        
        # Gap calcul
        gap_home = model_probs[:, 2] - test_df['prob_home'].values
        gap_away = model_probs[:, 0] - test_df['prob_away'].values
        
        test_df = test_df.copy()
        test_df['gap_home'] = gap_home
        test_df['gap_away'] = gap_away
        
        logger.info("Top Value Matches (Gap Home > 0.05):")
        logger.info(test_df[test_df['gap_home'] > 0.05][['Date', 'HomeTeam', 'AwayTeam', 'prob_home', 'gap_home']].tail(5))
        
        # Summary Feature Importance (Hybrid)
        importances = res_hybrid['model'].feature_importances_
        feat_names = res_hybrid['feature_names']
        indices = np.argsort(importances)[::-1]
        
        logger.info("Feature Importance (Hybrid Model):")
        for f in range(min(10, len(feat_names))):
            logger.info(f"{f + 1}. {feat_names[indices[f]]} ({importances[indices[f]]:.4f})")

        return res_pure, res_hybrid

if __name__ == "__main__":
    trainer = V3Trainer()
    trainer.run()
