import asyncio
import httpx
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class Ligue1Scraper:
    BASE_API_URL = "https://ma-api.ligue1.fr"
    SEASON = 2025  # Saison 2025-2026
    
    def __init__(self, base_path: str = "Data/raw"):
        self.date_str = datetime.now().strftime("%Y-%m-%d")
        self.output_dir = Path(base_path) / self.date_str
        self.client = httpx.AsyncClient(timeout=30.0)

    async def close(self):
        await self.client.aclose()

    def _ensure_dir(self, sub_dir: str):
        path = self.output_dir / sub_dir
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def fetch_and_save(self, url: str, filename: str, sub_dir: str):
        logger.info(f"Fetching {url}...")
        try:
            response = await self.client.get(url)
            response.raise_for_status()
            data = response.json()
            
            output_path = self._ensure_dir(sub_dir) / f"{filename}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            
            logger.info(f"Saved to {output_path}")
            return data
        except Exception as e:
            logger.error(f"Error fetching {url}: {e}")
            return None

    async def scrape_matches(self):
        """Récupère toutes les journées de la saison (1 à 34)"""
        logger.info(f"Scraping matches for season {self.SEASON}...")
        tasks = []
        for gw in range(1, 35):
            url = f"{self.BASE_API_URL}/championship-matches/championship/1/game-week/{gw}?season={self.SEASON}"
            tasks.append(self.fetch_and_save(url, f"gw_{gw:02d}", "matches"))
        
        await asyncio.gather(*tasks)

    async def scrape_standings(self):
        """Récupère les classements (Général, Domicile, Extérieur)"""
        logger.info("Scraping standings...")
        types = ["general", "home", "away"]
        tasks = []
        for t in types:
            url = f"{self.BASE_API_URL}/championship-standings/1/{t}?season={self.SEASON}"
            tasks.append(self.fetch_and_save(url, t, "standings"))
        
        await asyncio.gather(*tasks)

    async def scrape_club_stats(self):
        """Récupère les statistiques avancées des clubs"""
        logger.info("Scraping club stats...")
        stats = ["totalGoals", "totalAssists", "totalExpectedGoals", "averagePossession", "totalGoalsConceded"]
        tasks = []
        for s in stats:
            url = f"{self.BASE_API_URL}/championship-clubs-advanced-rankings/1/stat/{s}?season={self.SEASON}"
            tasks.append(self.fetch_and_save(url, f"clubs_{s}", "clubs"))
        
        await asyncio.gather(*tasks)

    async def scrape_player_stats(self):
        """Récupère les statistiques des joueurs (top 50)"""
        logger.info("Scraping player stats...")
        stats = ["goals", "assists", "expectedGoals"]
        tasks = []
        for s in stats:
            # On prend les 50 premiers pour avoir une bonne base
            url = f"{self.BASE_API_URL}/championship-players-advanced-rankings/1/stat/{s}?page=1&limit=50&season={self.SEASON}"
            tasks.append(self.fetch_and_save(url, f"players_{s}", "players"))
        
        await asyncio.gather(*tasks)

    async def scrape_match_details(self, match_ids: List[str]):
        """Récupère les détails (xG, stats) pour chaque match"""
        logger.info(f"Scraping details for {len(match_ids)} matches...")
        tasks = []
        for mid in match_ids:
            url = f"{self.BASE_API_URL}/championship-match/{mid}"
            tasks.append(self.fetch_and_save(url, mid, "match_details"))
        
        await asyncio.gather(*tasks)

    async def run_full_pipeline(self):
        logger.info(f"Starting full scraping pipeline for {self.date_str}...")
        
        # 1. Récupérer les matchs d'abord pour avoir les IDs
        matches_data = await self.scrape_matches()
        
        # Extraire tous les matchIds
        match_ids = []
        matches_dir = self.output_dir / "matches"
        for file in matches_dir.glob("gw_*.json"):
            with open(file, "r") as f:
                data = json.load(f)
                for m in data.get("matches", []):
                    if m.get("matchId"):
                        match_ids.append(m["matchId"])
        
        # 2. Récupérer le reste en parallèle
        await asyncio.gather(
            self.scrape_match_details(match_ids),
            self.scrape_standings(),
            self.scrape_club_stats(),
            self.scrape_player_stats()
        )
        logger.info("Pipeline complete.")

async def main():
    scraper = Ligue1Scraper()
    try:
        await scraper.run_full_pipeline()
    finally:
        await scraper.close()

if __name__ == "__main__":
    asyncio.run(main())
