import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import logging

# Configuration du logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, data_path="Data/features/features_v2.csv"):
        self.df = pd.read_csv(data_path)
        logger.info(f"Loaded dataset with {len(self.df)} rows and {len(self.df.columns)} columns.")

    def prepare_data(self):
        # Sort by game week (should already be sorted, but let's be safe)
        self.df = self.df.sort_values('gw')
        
        X = self.df.drop(columns=['result'])
        y = self.df['result']
        
        # Split chronologique: 70% Train, 30% Test
        split_idx = int(len(self.df) * 0.7)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        logger.info(f"Split: {len(X_train)} train rows, {len(X_test)} test rows.")
        
        # Scaling
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, X.columns

    def train_and_evaluate(self):
        X_train, X_test, y_train, y_test, feature_names = self.prepare_data()
        
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.05, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
        }
        
        results = {}
        
        for name, clf in models.items():
            logger.info(f"Training {name}...")
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            results[name] = {
                'model': clf,
                'accuracy': acc,
                'report': classification_report(y_test, y_pred, target_names=['Away', 'Draw', 'Home'])
            }
            logger.info(f"{name} Accuracy: {acc:.4f}")

        # Best Model Feature Importance (XGBoost)
        xgb = results['XGBoost']['model']
        importances = xgb.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        logger.info("Top Feature Importances (XGBoost):")
        for f in range(len(feature_names)):
            logger.info(f"{f + 1}. {feature_names[indices[f]]} ({importances[indices[f]]:.4f})")
            
        return results

if __name__ == "__main__":
    trainer = ModelTrainer()
    results = trainer.train_and_evaluate()
    
    # Résumé final
    print("\n" + "="*30)
    print("MATCHWINNER-AI BENCHMARK")
    print("="*30)
    for name, res in results.items():
        print(f"{name}: {res['accuracy']:.2%}")
    print("="*30)
    print("\nMeilleur rapport (XGBoost) :")
    print(results['XGBoost']['report'])
