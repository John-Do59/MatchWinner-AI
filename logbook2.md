# Logbook 2 : De la Data brute au Trading System (V1 - V6.3)

Ce journal retrace l'évolution technique et stratégique du projet **MatchWinner-AI**, passant d'un simple scraper de football à un moteur de décision probabiliste stable.

## 🏗️ Phase 1 : Acquisition & Scrapper (Fondations)
Le projet a débuté avec la mise en place d'un scraper robuste utilisant l'API d'API-Football.
- **Data Source** : 1235 matchs de Ligue 1 (Saisons 2022 à 2025).
- **Features initiales** : Scores, dates, équipes et cotes moyennes (AvgH, AvgD, AvgA).
- **Problème résolu** : Nettoyage des données manquantes et normalisation des probabilités implicites du marché (1/Odds).

## 📈 Phase 2 : Évolution Machine Learning (V1 - V4)
L'objectif était d'augmenter la précision de prédiction (Accuracy).
- **V1 - V3** : Mise en place des bases. Rolling stats sur 5 matchs (buts, tirs cadrés, corners).
- **V4 (Alpha Engine)** : 
    - **Inspiration Marché** : Intégration du système Elo et des probabilités bookmaker dans les features.
    - **Interactions de Features** : Croisement `Elo x xG Proxy` et `Marché x Stats`.
    - **Performance** : Montée à **54.8% d'accuracy** (seuil critique pour la Ligue 1).

## 💰 Phase 3 : Transition vers le Système Quant (V5)
Le passage au trading réel a révélé les faiblesses d'un modèle purement ML.
- **V5 (L'épreuve du feu)** :
    - Implémentation du **Kelly Criterion (0.25)** avec calibration **Isotonic**.
    - **Résultat** : Log Loss excellent, mais **Drawdown massif (-43% ROI)** dû à une sur-confiance du modèle (Overfitting de calibration).
    - **Leçon apprise** : Un bon modèle ML n'est pas forcément un bon système de trading.

## 🛡️ Phase 4 : Raffinement & Stabilité (V6 - V6.3)
Pivot vers une approche conservatrice de type "Hedge Fund".
- **V6 - V6.1** : Tests de "Safe Mode". Calibration **Sigmoid (Platt)** + **Shrinkage (50% puis 30%)**. Trop prudent (0 pari).
- **V6.2 (Exploration)** : Introduction du **Gap Proba (3%)** et limite de cotes (4.0). Bankroll intacte, signal activé.
- **V6.3 (Direct Alpha - État Actuel)** :
    - Suppression du shrinkage au profit d'un filtrage de précision extrême.
    - **Résultat** : **65 paris identifiés** sur la saison 2025.
    - **ROI FINAL** : **-0.5% (Breakeven)**. Le modèle a épongé la marge du bookmakers.
    - **Découverte Stratégique** : Une forte inefficience du marché a été identifiée sur les **victoires à l'extérieur (Away)**, représentant 63% des opportunités de valeur.

## 🏗️ Phase 5 : Architecture API Microservices (V7)
Afin de préparer l'interface (Dashboard Vue.js), une séparation stricte des responsabilités (Séparation of Concerns) a été implémentée :
- **FastAPI_ML (Le Cerveau)** : Isolé de la mémoire utilisateur. Il charge le modèle V6.3, effectue ses calculs probabilistes froids (`GET /trading/signals/scan`) et émet des signaux (opportunités) basés sur l'EV et le Kelly Criterion, sans rien stocker.
- **FastAPI_App (Le Système + Mémoire)** : Gère le monde réel. Il stocke les sessions, les paris utilisateurs (`Bet`), l'historique de capital (`BankrollHistory`) et s'assure du bon suivi de performance (`GET /trading/bankroll`).

## 🚀 Prochaines Étapes
1. **Frontend Vue.js (Dashboard V7)** : Développer l'interface connectée aux deux microservices pour afficher les signaux, enregistrer les ordres de paris, et tracer le graphique de capital (Bankroll).
2. **Multi-Ligues** : Tester la robustesse de la V6.3 sur la Premier League et la Liga.
3. **Data Live** : Intégrer les lineups (compositions d'équipes) 1h avant le match pour l'Alpha final.

---
*Date : 4 Avril 2026* | *Version : 7.0 - API Trading System Ready*
