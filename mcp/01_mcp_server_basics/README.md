# Library Management MCP Server (Beginner Demo)

This project is a simple Python MCP Server demo for a Library Management use case.
It shows the 3 core MCP concepts:

- Resources: read-only data exposed as URIs
- Tools: callable actions that can change data
- Prompts: reusable instruction templates for the model

## Project Files

- `server.py`: MCP Server with resources, tools, and prompts
- `database.py`: SQLite schema + data access helper functions
- `init_db.py`: One-time database initialization script
- `requirements.txt`: Python dependencies

## Prerequisites

- Python 3.10+

## Setup

1. Open terminal in this folder:

   ```bash
   cd library_mcp_demo
   ```

2. Create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Initialize database with sample data:

   ```bash
   python init_db.py
   ```

## Run the MCP Server

```bash
python server.py
```

Server endpoint (SSE):

- `http://localhost:8011/sse`

You can inspect it with MCP Inspector:

```bash
npx @modelcontextprotocol/inspector python server.py
```

## Simple Agent Client (Uses MCP Tool)

A minimal client is included in:

- `client_agent.py`

This script is intentionally simple and follows the same style as your earlier `test.py` demo:

1. Connects to MCP over SSE (`http://localhost:8011/sse`)
2. Creates one local proxy tool: `search_library(keyword)`
3. Forwards that call to MCP tool: `search_books`
4. Runs an Agent Framework agent with that tool

Run it in a second terminal (keep server running in first terminal):

```bash
python client_agent.py
```

Environment variables needed for the model client:

- `AZURE_OPENAI_ENDPOINT` (or `AZURE_AI_FOUNDRY_ENDPOINT`)
- `AZURE_OPENAI_DEPLOYMENT_NAME` (or `AZURE_OPENAI_DEPLOYMENT` / `AZURE_AI_FOUNDRY_MODEL`)
- `AZURE_OPENAI_API_KEY` (or `AZURE_AI_FOUNDRY_API_KEY`)

## SQLite Schema

The demo database (`library.db`) has 3 tables:

1. `books`
   - `book_id`, `title`, `author`, `category`, `available_copies`
2. `members`
   - `member_id`, `name`, `email`
3. `loans`
   - `loan_id`, `book_id`, `member_id`, `borrow_date`, `due_date`, `status`

Sample data included:

- 10 books
- 5 members
- active and returned loans

## Example Resource URIs

- `library://books`
- `library://books/1`
- `library://members/2`

## Example Tool Calls

- `search_books(keyword="python")`
- `check_availability(book_id=3)`
- `borrow_book(book_id=4, member_id=1)`
- `return_book(book_id=4, member_id=1)`
- `get_member_loans(member_id=2)`

## Example Prompts

The continuous client can load an MCP prompt with a topic or member ID. Enter these
commands while `client_agent.py` is running:

```text
/prompts
/prompt recommend_books Python
/prompt member_library_review 2
/prompt create_reading_plan SQL
```

After selecting a prompt, enter a normal request. The client retrieves the prompt
from the MCP server and keeps its instructions active for later requests. Reading-plan
requests beginning with `create`, `make`, or `build a reading plan` select the
`create_reading_plan` prompt automatically. For example:

```text
/prompt recommend_books Python
Recommend something for me.
```

The response should use the search tool, mention matching book IDs and availability,
and explain why the recommendations fit. Compare it with:

```text
/prompt create_reading_plan Python
Recommend something for me.
```

This response should instead produce a four-week plan ordered from beginner to
intermediate.

The client also keeps the last few turns as conversation context, so follow-up
requests such as `1` can refer to the previous assistant response.

## Resources vs Tools vs Prompts (Quick Explanation)

- Resource:
  - Think of this like a read-only API endpoint.
  - Example: `library://books/1` returns details for one book.

- Tool:
  - Think of this like a function call that does something.
  - Example: `borrow_book(...)` creates a loan and updates available copies.

- Prompt:
  - Think of this like a reusable instruction template.
  - Example: `create_reading_plan` tells the model how to produce a structured plan.