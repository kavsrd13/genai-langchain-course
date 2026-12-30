"""Database helpers — self-contained copy for the Streamlit demo."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(__file__).with_name("library.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(reset: bool = False) -> None:
    with get_connection() as conn:
        if reset:
            conn.executescript("DROP TABLE IF EXISTS loans; DROP TABLE IF EXISTS members; DROP TABLE IF EXISTS books;")

        conn.executescript("""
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
        """)

        if conn.execute("SELECT COUNT(*) AS c FROM books").fetchone()["c"] == 0:
            conn.executemany(
                "INSERT INTO books VALUES (?, ?, ?, ?, ?)",
                [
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
                ],
            )

        if conn.execute("SELECT COUNT(*) AS c FROM members").fetchone()["c"] == 0:
            conn.executemany(
                "INSERT INTO members VALUES (?, ?, ?)",
                [
                    (1, "Anita Kumar", "anita@example.com"),
                    (2, "Rahul Mehta", "rahul@example.com"),
                    (3, "Sana Ali", "sana@example.com"),
                    (4, "Vikram Rao", "vikram@example.com"),
                    (5, "Priya Nair", "priya@example.com"),
                ],
            )

        if conn.execute("SELECT COUNT(*) AS c FROM loans").fetchone()["c"] == 0:
            today = date.today()
            conn.executemany(
                "INSERT INTO loans VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (1, 1, 1, str(today - timedelta(days=3)),  str(today + timedelta(days=11)), "active"),
                    (2, 3, 2, str(today - timedelta(days=20)), str(today - timedelta(days=6)),  "active"),
                    (3, 2, 3, str(today - timedelta(days=15)), str(today - timedelta(days=1)),  "returned"),
                    (4, 5, 4, str(today - timedelta(days=10)), str(today + timedelta(days=4)),  "returned"),
                    (5, 9, 5, str(today - timedelta(days=1)),  str(today + timedelta(days=13)), "active"),
                ],
            )


def list_books() -> list:
    with get_connection() as conn:
        return conn.execute("SELECT * FROM books ORDER BY book_id").fetchall()


def get_book(book_id: int):
    with get_connection() as conn:
        return conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()


def get_member(member_id: int):
    with get_connection() as conn:
        return conn.execute("SELECT * FROM members WHERE member_id = ?", (member_id,)).fetchone()


def search_books(keyword: str) -> list:
    like = f"%{keyword}%"
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM books WHERE title LIKE ? OR author LIKE ? OR category LIKE ?",
            (like, like, like),
        ).fetchall()


def count_active_loans_for_book(book_id: int) -> int:
    with get_connection() as conn:
        return conn.execute(
            "SELECT COUNT(*) AS c FROM loans WHERE book_id = ? AND status = 'active'", (book_id,)
        ).fetchone()["c"]


def get_member_loans(member_id: int) -> list:
    with get_connection() as conn:
        return conn.execute(
            """SELECT l.*, b.title FROM loans l
               JOIN books b ON l.book_id = b.book_id
               WHERE l.member_id = ? ORDER BY l.loan_id""",
            (member_id,),
        ).fetchall()


def borrow_book(book_id: int, member_id: int) -> str:
    row = get_book(book_id)
    if row is None:
        return f"Book {book_id} not found."
    if int(row["available_copies"]) < 1:
        return f"Sorry, '{row['title']}' has no available copies."
    if get_member(member_id) is None:
        return f"Member {member_id} not found."
    today = date.today()
    due = today + timedelta(days=14)
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO loans (book_id, member_id, borrow_date, due_date, status) VALUES (?, ?, ?, ?, 'active')",
            (book_id, member_id, str(today), str(due)),
        )
        conn.execute("UPDATE books SET available_copies = available_copies - 1 WHERE book_id = ?", (book_id,))
    return f"✅ Borrowed '{row['title']}' (due {due})."


def return_book(book_id: int, member_id: int) -> str:
    with get_connection() as conn:
        loan = conn.execute(
            "SELECT * FROM loans WHERE book_id = ? AND member_id = ? AND status = 'active'",
            (book_id, member_id),
        ).fetchone()
        if loan is None:
            return f"No active loan found for book {book_id} / member {member_id}."
        conn.execute("UPDATE loans SET status = 'returned' WHERE loan_id = ?", (loan["loan_id"],))
        conn.execute("UPDATE books SET available_copies = available_copies + 1 WHERE book_id = ?", (book_id,))
    row = get_book(book_id)
    return f"✅ Returned '{row['title']}'. Thank you!"
