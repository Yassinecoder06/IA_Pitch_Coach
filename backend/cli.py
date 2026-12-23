"""
Maintenance command.

    python -m backend.cli migrate   Apply database migrations. The server also does this when it starts.
"""

from __future__ import annotations

import asyncio
import sys

from backend.db import database


async def migrate() -> None:
    await database.upgrade()
    print("Database is up to date.")


def main(argv: list[str]) -> int:
    if argv != ["migrate"]:
        print(__doc__)
        return 2
    asyncio.run(migrate())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
