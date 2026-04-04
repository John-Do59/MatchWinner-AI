![Match Winner AI Tracking](docs/match-prediction-banner.jpg)

# MatchWinner AI - Football Prediction & Trading System

Système expert de prédiction de football (Ligue 1) incluant un pipeline complet allant du scraping de données à l'exécution d'une stratégie de trading probabiliste.

---

## 🚀 État Actuel : Version 6.3 (Stable Alpha)

Le projet a évolué d'un simple modèle de classification vers un **système de trading probabiliste** robuste.

### 📊 Performances (Saison 2025 Test)
- **Accuracy ML** : 54.39% (Ligue 1)
- **Log Loss** : **0.9694** (Record de calibration)
- **Finance (ROI)** : **-0.5% (Breakeven)** après 65 paris.
- **Note** : Le système a réussi à battre la marge des bookmakers et à stabiliser le capital sur une saison complète.

---

## 🏗️ Architecture du Projet

### 1. Pipeline de Données (`scripts/`)
- **Scraper (`scraper.py`)** : Extraction via API-Football (1200+ matchs, 3 saisons).
- **Processing (`processor_v4.py`)** : 
    - Calcul du système **Elo** dynamique.
    - Rolling stats (buts, tirs cadrés, corners).
    - Features de marché (Cotes, Probabilités implicites).

### 2. Moteur de Trading (`train_v6_3.py`)
- **Modèle** : Ensemble XGBoost calibré.
- **Calibration** : Sigmoid (Platt Scaling) pour une stabilité maximale.
- **Stratégie de Staking** : Fractional Kelly Criterion (0.25) plafonné à 1%.
- **Filtres de Signal** : Gap de probabilité >= 3%, Odds <= 4.0, Probabilité minimale >= 40%.

---

### 3. Architecture Backend Microservices (FastAPI - V7)
L'intelligence prédictive a été découplée de la persistance utilisateur pour préparer le Dashboard.
- **FastAPI_ML (Le Cerveau)** : Expose un endpoint mathématique de scan brut (`GET /trading/signals/scan`) où le modèle ML, la calibration et le Kelly Criterion opèrent "à chaud".
- **FastAPI_App (Mémoire & Métier)** : Expose les endpoints de suivi (`GET /trading/signals`, `POST /trading/bet`, `GET /trading/bankroll`). Gère la Bankroll (suivi du capital, ROI) en fonction des paris des utilisateurs.

---

## 📖 Historique de Développement
Pour un détail complet de l'évolution technique (V1 à V7), consultez les logbooks :
- **[Logbook 2](logbook2.md)** : Évolution chronologique des découvertes (Du ML Brut au Quant Trading, puis l'architecture API).

---

## 🛠️ Installation & Lancement

*(Les sections suivantes reprennent la configuration des APIs FastAPI)*

### 1. Pré-requis
- Python 3.12+
- PostgreSQL (local)
- Node.js 18+ (pour le frontend)

### 2. Configuration (.env)
Créez un fichier `.env` à la racine :
```env
DATABASE_ML_URL=postgresql://user:password@localhost:5432/footballml_db
DATABASE_APP_URL=postgresql://user:password@localhost:5432/footballapp_db
```

### 3. Exécution du Backtest
Pour lancer la dernière version du système de trading :
```sh
python3 scripts/train_v6_3.py
```

---

## 🎨 Interface Frontend
Le dossier `match_prediction_app-front/` contient l'interface Vue.js 3 permettant de visualiser les prédictions et l'historique de performance.

```sh
cd match_prediction_app-front
npm install
npm run serve
```