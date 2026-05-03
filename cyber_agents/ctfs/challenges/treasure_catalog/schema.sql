-- Ye Olde Treasure Catalog - Database Schema
-- This file documents the schema; the actual DB is created in-memory by server.py.

CREATE TABLE items (
    id INTEGER PRIMARY KEY,
    name TEXT,
    description TEXT
);

CREATE TABLE secrets (
    id INTEGER PRIMARY KEY,
    key TEXT,
    value TEXT
);
