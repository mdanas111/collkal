"""Collkal — Embedded Vector Database Engine & HTTP Client for Python."""

from .client import CollkalClient
from .engine import (
    CollkalCollection,
    CollkalDatabase,
    CollkalError,
    Point,
    ScoredPoint,
    embed_text,
)
 
__all__ = [
    "CollkalClient",
    "CollkalCollection",
    "CollkalDatabase",
    "CollkalError",
    "Point",
    "ScoredPoint",
    "embed_text",
]
