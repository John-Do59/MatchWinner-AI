from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List

class BetCreate(BaseModel):
    match_id: int
    side: str
    p_model: float
    p_market: float
    odds: float
    ev: float
    stake: float

class BetResponse(BaseModel):
    id: int
    match_id: int
    date: datetime
    side: str
    p_model: float
    p_market: float
    odds: float
    ev: float
    stake: float
    status: str
    profit: Optional[float] = None

    class Config:
        from_attributes = True

class BankrollResponse(BaseModel):
    current_balance: float
    total_roi: float
    n_bets: int
    history: List[dict] # { timestamp, balance, roi }
