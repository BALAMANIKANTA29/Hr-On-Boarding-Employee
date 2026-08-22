"""
Database connection and session management.
"""
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine
)

from backend.config import config
from backend.database.models import Base
from backend.logging_config import get_logger

logger = get_logger(__name__)


class Database:
    """Async database manager."""

    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or config.database.url
        self.engine = None
        self.async_session_factory = None

    async def initialize(self) -> None:
        """Initialize database engine and create tables."""
        logger.info("Initializing database connection", url=self.database_url)

        self.engine = create_async_engine(
            self.database_url,
            echo=config.database.echo,
            pool_pre_ping=True,
        )

        self.async_session_factory = async_sessionmaker(
            self.engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        logger.info("Database initialized successfully")

    @asynccontextmanager
    async def get_session(self):
        """Get an async database session as a context manager."""
        async with self.async_session_factory() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise

    async def close(self) -> None:
        """Close database connections."""
        if self.engine:
            await self.engine.dispose()
            logger.info("Database connection closed")


# Global database instance
db = Database()
