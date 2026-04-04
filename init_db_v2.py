import sys
import os
from pathlib import Path

# Load env file just to be sure
from dotenv import load_dotenv
load_dotenv(".env")

# INIT ML DB
sys.path.append(os.path.abspath("FastAPI_ML"))
from app.database import engine as ml_engine, Base as ml_Base
import app.models.match  # Load models to attach to Base

ml_Base.metadata.create_all(bind=ml_engine)
print("✅ ML DB (footballapp_ml_v2) tables created via SQLAlchemy!")
sys.path.pop()

# INIT APP DB
sys.path.append(os.path.abspath("FastAPI_App"))
from app.database import engine as app_engine, Base as app_Base
import app.models.user
import app.models.team

app_Base.metadata.create_all(bind=app_engine)
print("✅ App DB (footballapp_app_v2) tables created via SQLAlchemy!")
