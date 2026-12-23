"""Recording retention: the owner chooses whether audio is kept, and for how long."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Optional

from sqlalchemy import or_, select

from backend.db import database
from backend.db.models import Profile, Rehearsal
from backend.db.types import utcnow

logger = logging.getLogger(__name__)


async def drop_recording(rehearsal_id: str, profile_id: Optional[str] = None) -> bool:
    """Deletes a take's audio file; the report and transcript stay."""
    from backend.rehearsals.service import recordings_dir

    async with database.session() as s:
        r = await s.get(Rehearsal, rehearsal_id)
        if not r or (profile_id and r.profile_id != profile_id) or not r.audio_path:
            return False
        (recordings_dir() / r.audio_path).unlink(missing_ok=True)
        r.audio_path = None
        return True


async def sweep_recordings(profile_id: Optional[str] = None) -> int:
    """Applies the owner's choice to its stored recordings. Returns how many were deleted."""
    async with database.session() as s:
        q = select(Profile).where(or_(Profile.keep_recordings.is_(False), Profile.recording_retention_days.is_not(None)))
        if profile_id:
            q = q.where(Profile.id == profile_id)
        ids = []
        for p in (await s.execute(q)).scalars().all():
            takes = select(Rehearsal.id).where(
                Rehearsal.profile_id == p.id, Rehearsal.audio_path.is_not(None), Rehearsal.status.in_(("done", "failed")))
            if p.keep_recordings:
                takes = takes.where(Rehearsal.created_at < utcnow() - timedelta(days=p.recording_retention_days))
            ids += (await s.execute(takes)).scalars().all()
    for rid in ids:
        await drop_recording(rid)
    if ids:
        logger.info(f"[Privacy] Deleted {len(ids)} recording(s) per retention settings.")
    return len(ids)
