"""Initialize the SQLite database for the Library MCP demo."""

import database


if __name__ == "__main__":
    database.init_db(reset=True)
    print("Database initialized with sample data at library.db")