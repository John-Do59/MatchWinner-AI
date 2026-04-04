from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime

from ..database import Base


class Bet(Base):
    """
    Paris placés par l'utilisateur.
    Gérés dans l'API App (système + mémoire).
    """
    __tablename__ = "bets"

    id         = Column(Integer, primary_key=True, index=True)
    user_id    = Column(Integer, ForeignKey("user.id", ondelete="CASCADE"), nullable=False, default=1)
    
    # Référence "faible" vers la DB ML
    match_id   = Column(Integer, nullable=False, index=True)
    
    date       = Column(DateTime, default=datetime.utcnow)
    side       = Column(String(10), nullable=False)  # Home, Draw, Away
    p_model    = Column(Float, nullable=False)
    p_market   = Column(Float, nullable=False)
    odds       = Column(Float, nullable=False)
    ev         = Column(Float, nullable=False)
    
    stake      = Column(Float, nullable=False)       # Kelly fractionné (montant en euros/unités misé)
    status     = Column(String(20), default="pending")  # pending, won, lost, void
    profit     = Column(Float, nullable=True)

    # Note: On lie au user pour un vrai MVP complet
    user       = relationship("User")


class BankrollHistory(Base):
    """
    Historique de l'évolution du capital de l'utilisateur.
    """
    __tablename__ = "bankroll_history"

    id              = Column(Integer, primary_key=True, index=True)
    user_id         = Column(Integer, ForeignKey("user.id", ondelete="CASCADE"), nullable=False, default=1)
    
    timestamp       = Column(DateTime, default=datetime.utcnow)
    current_balance = Column(Float, nullable=False)
    total_roi       = Column(Float, nullable=False)
    n_bets          = Column(Integer, nullable=False)
    
    user            = relationship("User")
