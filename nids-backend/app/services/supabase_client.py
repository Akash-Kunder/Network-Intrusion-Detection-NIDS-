from app.core.db import get_supabase
from app.core.config import settings
from loguru import logger

TABLE = settings.SUPABASE_TABLE_DETECTIONS

def save_detection(data: dict):
    supa = get_supabase()
    if not supa:
        logger.warning("Supabase not configured, skipping insert.")
        return None

    resp = supa.table(TABLE).insert(data).execute()
    return resp.data if hasattr(resp, "data") else None
