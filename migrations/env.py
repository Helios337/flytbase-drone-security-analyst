"""Alembic environment wired to the application's settings and metadata."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.config import get_settings
from app.database.models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# The database URL comes from application settings (env var DATABASE_URL), never
# from a checked-in literal.
config.set_main_option("sqlalchemy.url", get_settings().database_url)

target_metadata = Base.metadata



def include_object(obj, name, type_, reflected, compare_to):
    """Skip the full-text GIN indexes, which migrations create in raw SQL."""
    return not (type_ == "index" and name and name.endswith("_fts"))

def run_migrations_offline() -> None:
    context.configure(
        include_object=include_object,
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            include_object=include_object,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
