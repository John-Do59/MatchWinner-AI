from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List

from ..database import get_db
from ..schemas.trading import BetCreate, BetResponse, BankrollResponse
from ..services.trading_service import trading_service

router = APIRouter(
    prefix="/trading",
    tags=["Trading"]
)

@router.get("/signals", response_model=List[BetResponse])
def get_bets(status: str = None, db: Session = Depends(get_db)):
    """
    Retourne la liste des paris placés (Trading Signals enregistrés en mémoire).
    Peut être filtré par statut (pending, won, lost).
    """
    try:
        # En MVP on force l'utilisateur admin = 1
        bets = trading_service.get_bets(db, user_id=1, status=status)
        return bets
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/bet", response_model=BetResponse)
def place_bet(bet: BetCreate, db: Session = Depends(get_db)):
    """
    Place un pari suite à l'analyse du cerveau ML. L'état initial du pari est "pending".
    """
    try:
        new_bet = trading_service.place_bet(db, bet, user_id=1)
        return new_bet
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/bankroll", response_model=BankrollResponse)
def get_bankroll(db: Session = Depends(get_db)):
    """
    Renvoie l'état global du capital et son historique d'évolution pour tracer un graphique.
    """
    try:
        res = trading_service.get_bankroll(db, user_id=1)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
