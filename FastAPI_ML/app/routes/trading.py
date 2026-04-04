from fastapi import APIRouter, HTTPException
from ..services.trading_service import trading_service

router = APIRouter(
    prefix="/trading",
    tags=["Trading"]
)

@router.get("/signals/scan")
def scan_trading_signals(limit: int = 10):
    """
    Exécute le moteur V6.3 sur les matchs à venir.
    Retourne les signaux d'opportunités de paris avec Expected Value (EV) et Kelly Stake recommandés.
    """
    try:
        signals = trading_service.scan_opportunities(limit=limit)
        return {"status": "success", "count": len(signals), "signals": signals}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
