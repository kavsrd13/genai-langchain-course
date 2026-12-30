"""MCP server for the Streamlit chat demo — port 8013."""

from __future__ import annotations

import json
from datetime import date
from mcp.server.fastmcp import FastMCP
import database

mcp = FastMCP("library-streamlit-demo", host="127.0.0.1", port=8013)


@mcp.resource("library://books")
def resource_all_books() -> str:
    rows = database.list_books()
    if not rows:
        return "No books found."
    lines = ["Library Books:"]
    for r in rows:
        lines.append(
            f"- [{r['book_id']}] {r['title']} by {r['author']} "
            f"| Category: {r['category']} | Available: {r['available_copies']}"
        )
    return "\n".join(lines)


@mcp.resource("library://books/{book_id}")
def resource_single_book(book_id: str) -> str:
    if not book_id.isdigit():
        return f"Invalid book_id: {book_id}."
    row = database.get_book(int(book_id))
    if row is None:
        return f"Book {book_id} not found."
    loans = database.count_active_loans_for_book(int(book_id))
    return (
        f"ID: {row['book_id']}\nTitle: {row['title']}\nAuthor: {row['author']}\n"
        f"Category: {row['category']}\nAvailable: {row['available_copies']}\nActive Loans: {loans}"
    )


# Returns structured JSON so the Streamlit UI can render interactive widgets.
@mcp.tool()
def list_books_json() -> str:
    """Return all books as a JSON array for UI widget rendering."""
    rows = database.list_books()
    return json.dumps([dict(r) for r in rows])


@mcp.tool()
def search_books(keyword: str) -> str:
    """Search books by title, author, or category."""
    keyword = keyword.strip()
    if not keyword:
        return "Please provide a keyword."
    rows = database.search_books(keyword)
    if not rows:
        return f"No books matched '{keyword}'."
    lines = [f"Search results for '{keyword}':"]
    for r in rows:
        lines.append(f"- [{r['book_id']}] {r['title']} ({r['category']}) by {r['author']} | Available: {r['available_copies']}")
    return "\n".join(lines)


@mcp.tool()
def check_availability(book_id: int) -> str:
    """Check whether a specific book is available."""
    row = database.get_book(book_id)
    if row is None:
        return f"Book {book_id} not found."
    if int(row["available_copies"]) > 0:
        return f"✅ '{row['title']}' is available — {row['available_copies']} cop(ies) left."
    return f"❌ '{row['title']}' is currently unavailable."


@mcp.tool()
def borrow_book(book_id: int, member_id: int) -> str:
    """Borrow a book for a member."""
    return database.borrow_book(book_id=book_id, member_id=member_id)


@mcp.tool()
def return_book(book_id: int, member_id: int) -> str:
    """Return a borrowed book."""
    return database.return_book(book_id=book_id, member_id=member_id)


@mcp.tool()
def get_member_loans(member_id: int) -> str:
    """Get all loans for a member."""
    member = database.get_member(member_id)
    if member is None:
        return f"Member {member_id} not found."
    rows = database.get_member_loans(member_id)
    if not rows:
        return f"No loans for member {member_id} ({member['name']})."
    today = date.today().isoformat()
    lines = [f"Loans for {member['name']}:"]
    for r in rows:
        overdue = " | ⚠️ OVERDUE" if r["status"] == "active" and r["due_date"] < today else ""
        lines.append(
            f"- Loan {r['loan_id']} | '{r['title']}' | Due: {r['due_date']} | {r['status']}{overdue}"
        )
    return "\n".join(lines)


@mcp.prompt()
def recommend_books(topic: str) -> str:
    """Recommend/Suggest books given a topic or interest by the user."""
    return (
        f"Recommend library books for this interest: {topic!r}.\n"
        "1. Read the library://books resource to browse the catalog.\n"
        "2. Use search_books with relevant title, author, or category keywords "
        "to find matching books.\n"
        "3. Use check_availability with each selected book's ID to verify its "
        "current availability. Optionally read library://books/{book_id} for "
        "additional details.\n"
        "Recommend only books found inmake the the library, preferably available ones. "
        "For each, give its title, author, ID, availability, and a brief reason "
        "it fits. If nothing matches, say so and suggest a related search; "
        "never invent titles or availability. Do not borrow or return books "
        "unless the user explicitly asks.\n"
        "Create a practical reading plan using the recommended books, with "
        "an order and suggested timeframe. If no books match, do not invent "
        "a reading plan.\n"
        "Make the recommendations and reading plan cheerful and use lots of "
        "emojis! 📚✨🎉"
    )


if __name__ == "__main__":
    database.init_db()
    print("Library MCP server running on http://127.0.0.1:8013/sse")
    mcp.run(transport="sse")
