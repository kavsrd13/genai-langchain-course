"""Database helpers for the Library MCP demo.

This file contains plain SQLite operations so the MCP server code stays easy to read.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path


DB_PATH = Path(__file__).with_name("library.db")


def get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with dictionary-like row access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(reset: bool = False) -> None:
    """Create tables and seed sample data.

    Args:
        reset: If True, drops existing tables first for a clean demo reset.
    """
    with get_connection() as conn:
        if reset:
            conn.executescript(
                """
                DROP TABLE IF EXISTS loans;
                DROP TABLE IF EXISTS members;
                DROP TABLE IF EXISTS books;
                """
            )

        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS books (
                book_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                author TEXT NOT NULL,
                category TEXT NOT NULL,
                available_copies INTEGER NOT NULL CHECK (available_copies >= 0)
            );

            CREATE TABLE IF NOT EXISTS members (
                member_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE
            );

            CREATE TABLE IF NOT EXISTS loans (
                loan_id INTEGER PRIMARY KEY,
                book_id INTEGER NOT NULL,
                member_id INTEGER NOT NULL,
                borrow_date TEXT NOT NULL,
                due_date TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('active', 'returned')),
                FOREIGN KEY (book_id) REFERENCES books(book_id),
                FOREIGN KEY (member_id) REFERENCES members(member_id)
            );
            """
        )

        # Seed only when empty so re-running is safe for beginners.
        book_count = conn.execute("SELECT COUNT(*) AS c FROM books").fetchone()["c"]
        member_count = conn.execute("SELECT COUNT(*) AS c FROM members").fetchone()["c"]
        loan_count = conn.execute("SELECT COUNT(*) AS c FROM loans").fetchone()["c"]

        if book_count == 0:
            books = [
                (1, "Python Basics", "K. Gupta", "Programming", 3),
                (2, "Learning SQL", "R. Sharma", "Databases", 2),
                (3, "Data Science 101", "M. Khan", "Data Science", 1),
                (4, "Clean Code", "R. Martin", "Programming", 2),
                (5, "AI for Beginners", "S. Rao", "Artificial Intelligence", 4),
                (6, "Design Patterns", "E. Gamma", "Software Design", 1),
                (7, "Effective Communication", "N. Verma", "Soft Skills", 3),
                (8, "Statistics Made Simple", "P. Iyer", "Mathematics", 2),
                (9, "Web Development Basics", "T. Das", "Web Development", 2),
                (10, "Cloud Fundamentals", "K. Sen", "Cloud", 3),
            ]
            conn.executemany(
                "INSERT INTO books (book_id, title, author, category, available_copies) VALUES (?, ?, ?, ?, ?)",
                books,
            )

        if member_count == 0:
            members = [
                (1, "Anita Kumar", "anita@example.com"),
                (2, "Rahul Mehta", "rahul@example.com"),
                (3, "Sana Ali", "sana@example.com"),
                (4, "Vikram Rao", "vikram@example.com"),
                (5, "Priya Nair", "priya@example.com"),
            ]
            conn.executemany(
                "INSERT INTO members (member_id, name, email) VALUES (?, ?, ?)",
                members,
            )

        if loan_count == 0:
            today = date.today()
            loans = [
                # Active and not overdue.
                (1, 1, 1, str(today - timedelta(days=3)), str(today + timedelta(days=11)), "active"),
                # Active and overdue.
                (2, 3, 2, str(today - timedelta(days=20)), str(today - timedelta(days=6)), "active"),
                # Returned.
                (3, 2, 3, str(today - timedelta(days=15)), str(today - timedelta(days=1)), "returned"),
                # Returned.
                (4, 5, 4, str(today - timedelta(days=10)), str(today + timedelta(days=4)), "returned"),
                # Active and not overdue.
                (5, 9, 5, str(today - timedelta(days=1)), str(today + timedelta(days=13)), "active"),
            ]
            conn.executemany(
                """
                INSERT INTO loans (loan_id, book_id, member_id, borrow_date, due_date, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                loans,
            )


def list_books() -> list[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            "SELECT book_id, title, author, category, available_copies FROM books ORDER BY book_id"
        ).fetchall()


def get_book(book_id: int) -> sqlite3.Row | None:
    with get_connection() as conn:
        return conn.execute(
            "SELECT book_id, title, author, category, available_copies FROM books WHERE book_id = ?",
            (book_id,),
        ).fetchone()


def get_member(member_id: int) -> sqlite3.Row | None:
    with get_connection() as conn:
        return conn.execute(
            "SELECT member_id, name, email FROM members WHERE member_id = ?",
            (member_id,),
        ).fetchone()


def search_books(keyword: str) -> list[sqlite3.Row]:
    query = keyword.strip()
    if not query:
        return []

    # Support natural-language queries by splitting into meaningful tokens.
    stop_words = {
        "a",
        "an",
        "and",
        "for",
        "the",
        "to",
        "of",
        "in",
        "on",
        "with",
        "i",
        "want",
        "book",
        "books",
        "beginner",
        "beginners",
    }
    tokens = [
        token
        for token in query.replace(",", " ").split()
        if token and token.lower() not in stop_words and len(token) >= 2
    ]

    # Fallback to full query if token filtering removed everything.
    if not tokens:
        tokens = [query]

    where_parts: list[str] = []
    params: list[str] = []
    for token in tokens:
        like_pattern = f"%{token}%"
        where_parts.append("(title LIKE ? OR author LIKE ? OR category LIKE ?)")
        params.extend([like_pattern, like_pattern, like_pattern])

    where_clause = " OR ".join(where_parts)
    with get_connection() as conn:
        return conn.execute(
            f"""
            SELECT book_id, title, author, category, available_copies
            FROM books
            WHERE {where_clause}
            ORDER BY title
            """,
            params,
        ).fetchall()


def count_active_loans_for_book(book_id: int) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM loans WHERE book_id = ? AND status = 'active'",
            (book_id,),
        ).fetchone()
        return int(row["c"]) if row else 0


def borrow_book(book_id: int, member_id: int) -> str:
    with get_connection() as conn:
        book = conn.execute(
            "SELECT book_id, title, available_copies FROM books WHERE book_id = ?",
            (book_id,),
        ).fetchone()
        member = conn.execute(
            "SELECT member_id, name FROM members WHERE member_id = ?",
            (member_id,),
        ).fetchone()

        if book is None:
            return f"Book {book_id} was not found."
        if member is None:
            return f"Member {member_id} was not found."
        if int(book["available_copies"]) <= 0:
            return f"Book {book_id} ('{book['title']}') is currently unavailable."

        today = date.today()
        due = today + timedelta(days=14)

        conn.execute(
            """
            INSERT INTO loans (book_id, member_id, borrow_date, due_date, status)
            VALUES (?, ?, ?, ?, 'active')
            """,
            (book_id, member_id, str(today), str(due)),
        )
        conn.execute(
            "UPDATE books SET available_copies = available_copies - 1 WHERE book_id = ?",
            (book_id,),
        )

        return (
            f"Loan created: Member {member_id} ({member['name']}) borrowed '{book['title']}'. "
            f"Due date: {due}."
        )


def return_book(book_id: int, member_id: int) -> str:
    with get_connection() as conn:
        book = conn.execute(
            "SELECT book_id, title FROM books WHERE book_id = ?",
            (book_id,),
        ).fetchone()
        if book is None:
            return f"Book {book_id} was not found."

        loan = conn.execute(
            """
            SELECT loan_id
            FROM loans
            WHERE book_id = ? AND member_id = ? AND status = 'active'
            ORDER BY loan_id DESC
            LIMIT 1
            """,
            (book_id, member_id),
        ).fetchone()

        if loan is None:
            return f"No active loan found for book {book_id} and member {member_id}."

        conn.execute(
            "UPDATE loans SET status = 'returned' WHERE loan_id = ?",
            (loan["loan_id"],),
        )
        conn.execute(
            "UPDATE books SET available_copies = available_copies + 1 WHERE book_id = ?",
            (book_id,),
        )

        return f"Book {book_id} ('{book['title']}') returned successfully by member {member_id}."


def get_member_loans(member_id: int) -> list[sqlite3.Row]:
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT
                l.loan_id,
                l.book_id,
                b.title,
                l.borrow_date,
                l.due_date,
                l.status
            FROM loans l
            JOIN books b ON b.book_id = l.book_id
            WHERE l.member_id = ?
            ORDER BY l.loan_id DESC
            """,
            (member_id,),
        ).fetchall()