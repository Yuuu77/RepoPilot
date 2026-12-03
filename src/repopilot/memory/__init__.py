"""Long-term, per-project memory backed by the existing SQLite session database.

Memory is optional background context; it never grants permissions or changes
TaskState completion semantics.
"""
