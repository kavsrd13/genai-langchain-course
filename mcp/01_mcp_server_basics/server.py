"""Beginner-friendly MCP Server for a Library Management demo.

Run this file after initializing the database:
    python init_db.py
    python server.py

Inspect with MCP Inspector (run in a second terminal after starting the server):
    npx @modelcontextprotocol/inspector --server-url http://127.0.0.1:8000/sse --transport sse
"""

from __future__ import annotations

from datetime import date

from mcp.server.fastmcp import FastMCP

import database


# Create the MCP server instance.
mcp = FastMCP("library-management-demo", host="127.0.0.1", port=8011)


# MCP Resource:
# A Resource is read-only data exposed by URI. The AI can read it for context.
@mcp.resource("library://books")
def resource_all_books() -> str:
    """Return a readable list of all books in the library."""
    rows = database.list_books()
    if not rows:
        return "No books found in the catalog."

    lines = ["Library Books:"]
    for row in rows:
        lines.append(
            f"- [{row['book_id']}] {row['title']} by {row['author']} "
            f"| Category: {row['category']} | Available: {row['available_copies']}"
        )
    return "\n".join(lines)


# MCP Resource:
# This URI returns one specific book by its id.
@mcp.resource("library://books/{book_id}")
def resource_single_book(book_id: str) -> str:
    """Return details for one book."""
    if not book_id.isdigit():
        return f"Invalid book_id: {book_id}. Please provide a numeric id."

    row = database.get_book(int(book_id))
    if row is None:
        return f"Book {book_id} not found."

    active_loans = database.count_active_loans_for_book(int(book_id))
    return (
        f"Book Details\n"
        f"ID: {row['book_id']}\n"
        f"Title: {row['title']}\n"
        f"Author: {row['author']}\n"
        f"Category: {row['category']}\n"
        f"Available Copies: {row['available_copies']}\n"
        f"Active Loans: {active_loans}"
    )


# MCP Resource:
# This URI returns one member's profile.
@mcp.resource("library://members/{member_id}")
def resource_single_member(member_id: str) -> str:
    """Return details for one library member."""
    if not member_id.isdigit():
        return f"Invalid member_id: {member_id}. Please provide a numeric id."

    row = database.get_member(int(member_id))
    if row is None:
        return f"Member {member_id} not found."

    return (
        f"Member Details\n"
        f"ID: {row['member_id']}\n"
        f"Name: {row['name']}\n"
        f"Email: {row['email']}"
    )


# MCP Tool:
# A Tool is an action/function the AI can call when it needs to do work.
@mcp.tool()
def search_books(keyword: str) -> str:
    """Search books by title, author, or category."""
    keyword = keyword.strip()
    if not keyword:
        return "Please provide a keyword to search."

    rows = database.search_books(keyword)
    if not rows:
        return f"No books matched '{keyword}'."

    lines = [f"Search results for '{keyword}':"]
    for row in rows:
        lines.append(
            f"- [{row['book_id']}] {row['title']} ({row['category']}) "
            f"by {row['author']} | Available: {row['available_copies']}"
        )
    return "\n".join(lines)


@mcp.tool()
def check_availability(book_id: int) -> str:
    """Check whether a specific book is currently available."""
    row = database.get_book(book_id)
    if row is None:
        return f"Book {book_id} not found."

    if int(row["available_copies"]) > 0:
        return (
            f"Book {book_id} ('{row['title']}') is available. "
            f"Copies available: {row['available_copies']}."
        )
    return f"Book {book_id} ('{row['title']}') is currently unavailable."


@mcp.tool()
def borrow_book(book_id: int, member_id: int) -> str:
    """Create a loan and reduce available copies by 1."""
    return database.borrow_book(book_id=book_id, member_id=member_id)


@mcp.tool()
def return_book(book_id: int, member_id: int) -> str:
    """Mark active loan as returned and increase available copies by 1."""
    return database.return_book(book_id=book_id, member_id=member_id)


@mcp.tool()
def get_member_loans(member_id: int) -> str:
    """Get all loans for a member, showing active and returned books."""
    member = database.get_member(member_id)
    if member is None:
        return f"Member {member_id} not found."

    rows = database.get_member_loans(member_id)
    if not rows:
        return f"No loans found for member {member_id} ({member['name']})."

    today = date.today().isoformat()
    lines = [f"Loans for member {member_id} ({member['name']}):"]
    for row in rows:
        overdue_flag = ""
        if row["status"] == "active" and row["due_date"] < today:
            overdue_flag = " | OVERDUE"
        lines.append(
            f"- Loan {row['loan_id']} | Book {row['book_id']} '{row['title']}' "
            f"| Borrowed: {row['borrow_date']} | Due: {row['due_date']} "
            f"| Status: {row['status']}{overdue_flag}"
        )
    return "\n".join(lines)


# MCP Prompt:
# A Prompt is a reusable instruction template that guides the model's behavior.
@mcp.prompt()
def recommend_books(topic: str) -> str:
    """Create a recommendation task for a specific topic or genre."""
    return (
        f"Recommend books about '{topic}'. "
        "Use search_books with the topic as the keyword. "
        "Only recommend books returned by the tool, mention each book's ID and availability, "
        "and explain briefly why each recommendation fits. "
        "If no books match, say so instead of inventing titles."
    )


@mcp.prompt()
def member_library_review(member_id: int) -> str:
    """Create a loan-review task for a specific numeric member ID."""
    return (
        f"Review the library activity for member_id {member_id}. "
        "Call get_member_loans with exactly this member_id before answering. "
        "Report active and returned loans separately, identify overdue active loans, "
        "and recommend a concrete next action. "
        "If the member does not exist, report that clearly and do not invent account details."
    )


@mcp.prompt()
def create_reading_plan(topic: str) -> str:
    """Create a structured beginner reading-plan task for a specific topic."""
    return (
        f"Build a four-week beginner reading plan about '{topic}'. "
        "First call search_books with the topic. "
        "Use only matching books from the tool result, prefer books with available copies, "
        "order the plan from beginner to intermediate, and include the book ID, title, "
        "reason, and suggested week for each selection. "
        "Do not claim a book is available unless the tool result shows available copies."
    )


if __name__ == "__main__":
    # Ensure tables/sample data exist before starting.
    database.init_db()
    print("Starting Library MCP server on http://localhost:8011/sse")
    mcp.run(transport="sse")