"""
Internal Database Microservice (FastAPI + SQLite)
=================================================
This service simulates a private corporate internal API that manages:
1. Customer profiles (ID, Name, Membership Tier, Email)
2. Customer order history (Order ID, Amount, Status)

In our agent architecture, external LLMs cannot access this database directly.
Instead, the MCP Server connects to this service over Docker's internal network.
"""

import sqlite3
from fastapi import FastAPI, HTTPException

# Initialize FastAPI application
app = FastAPI(
    title="Internal Database Service",
    description="Private corporate microservice for customer and order management",
    version="1.0.0"
)

# SQLite database file path (created automatically in the working directory)
DB_PATH = "store.db"


def init_db():
    """
    Initialize SQLite tables and insert default seed records.
    Runs once when the application starts up.
    
    Note on `check_same_thread=False`:
    FastAPI handles concurrent requests across multiple threads. Setting this flag
    allows SQLite connections to be safely used within individual request scopes.
    """
    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        # 1. Create Customers table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                id TEXT PRIMARY KEY,
                name TEXT,
                tier TEXT,
                email TEXT
            )
        """)

        # 2. Create Orders table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT,
                amount REAL,
                status TEXT
            )
        """)

        # 3. Seed demo customers (INSERT OR IGNORE avoids duplicates on restart)
        conn.execute("INSERT OR IGNORE INTO customers VALUES ('C101', 'Alice Johnson', 'Platinum', 'alice@company.com')")
        conn.execute("INSERT OR IGNORE INTO customers VALUES ('C102', 'Bob Smith', 'Gold', 'bob@company.com')")

        # 4. Seed demo orders
        conn.execute("INSERT OR IGNORE INTO orders VALUES ('ORD-501', 'C101', 349.50, 'Delivered')")
        conn.execute("INSERT OR IGNORE INTO orders VALUES ('ORD-502', 'C101', 89.00, 'Shipped')")
        conn.execute("INSERT OR IGNORE INTO orders VALUES ('ORD-503', 'C102', 1200.00, 'Processing')")


# Ensure database tables and seed data exist at boot time
init_db()


@app.get("/health", tags=["System"])
def health_check():
    """Lightweight endpoint used by Docker health checks to confirm service is alive."""
    return {"status": "healthy", "service": "db-service"}


@app.get("/customers/{customer_id}", tags=["Customers"])
def get_customer(customer_id: str):
    """
    Retrieve customer profile by ID.
    Returns 404 if the customer does not exist.
    """
    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute("SELECT id, name, tier, email FROM customers WHERE id = ?", (customer_id,))
        row = cur.fetchone()

        if not row:
            raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found")

        return {
            "id": row[0],
            "name": row[1],
            "tier": row[2],
            "email": row[3]
        }


@app.get("/orders", tags=["Orders"])
def get_orders(customer_id: str, limit: int = 5):
    """
    Retrieve recent orders for a specific customer ID, up to the given limit.
    Returns an empty list if no orders are found.
    """
    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT order_id, amount, status FROM orders WHERE customer_id = ? LIMIT ?",
            (customer_id, limit)
        )
        rows = cur.fetchall()

        return [
            {"order_id": r[0], "amount": r[1], "status": r[2]}
            for r in rows
        ]
