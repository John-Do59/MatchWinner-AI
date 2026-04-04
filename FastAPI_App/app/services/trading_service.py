from sqlalchemy.orm import Session
from datetime import datetime
from ..models.trading import Bet, BankrollHistory
from ..schemas.trading import BetCreate

class TradingService:
    def place_bet(self, db: Session, bet_data: BetCreate, user_id: int = 1):
        """
        Enregistre un nouveau pari en se basant sur une opportunité.
        Met à jour la BankrollHistory.
        """
        # 1. Enregistrement du bet
        new_bet = Bet(
            user_id=user_id,
            match_id=bet_data.match_id,
            side=bet_data.side,
            p_model=bet_data.p_model,
            p_market=bet_data.p_market,
            odds=bet_data.odds,
            ev=bet_data.ev,
            stake=bet_data.stake,
            status="pending"
        )
        db.add(new_bet)
        
        # 2. Récupérer ou initialiser la balance
        last_history = db.query(BankrollHistory).filter(BankrollHistory.user_id == user_id).order_by(BankrollHistory.id.desc()).first()
        current_balance = last_history.current_balance if last_history else 100.0
        n_bets = last_history.n_bets if last_history else 0
        
        # 3. Mettre à jour l'historique (Note : la balance ne descend pas directement si on traque le profit final,
        # mais on peut choisir de déduire la mise ici et de rembourser+distribuer le gain plus tard.
        # Pour une vue ROI simple MVP, on enregistre l'état *post* pari comme étant inchangé en cash jusqu'à résolution).
        new_history = BankrollHistory(
            user_id=user_id,
            timestamp=datetime.utcnow(),
            current_balance=current_balance,  # On ne déduit pas la mise tant que le pari est pending (ou selon logique métier)
            total_roi=last_history.total_roi if last_history else 0.0,
            n_bets=n_bets + 1
        )
        db.add(new_history)
        
        db.commit()
        db.refresh(new_bet)
        return new_bet

    def get_bets(self, db: Session, user_id: int = 1, status: str = None):
        """
        Retourne les paris enregistrés, optionnellement filtrés par statut.
        """
        query = db.query(Bet).filter(Bet.user_id == user_id)
        if status:
            query = query.filter(Bet.status == status)
        return query.order_by(Bet.date.desc()).all()

    def get_bankroll(self, db: Session, user_id: int = 1):
        """
        Résumé de la bankroll et historique.
        """
        history = db.query(BankrollHistory).filter(BankrollHistory.user_id == user_id).order_by(BankrollHistory.id.asc()).all()
        
        if not history:
            return {
                "current_balance": 100.0,
                "total_roi": 0.0,
                "n_bets": 0,
                "history": [{"timestamp": datetime.utcnow().isoformat(), "balance": 100.0, "roi": 0.0}]
            }
            
        last = history[-1]
        
        hist_data = [
            {"timestamp": h.timestamp.isoformat(), "balance": h.current_balance, "roi": h.total_roi}
            for h in history
        ]
        
        return {
            "current_balance": last.current_balance,
            "total_roi": last.total_roi,
            "n_bets": last.n_bets,
            "history": hist_data
        }

trading_service = TradingService()
