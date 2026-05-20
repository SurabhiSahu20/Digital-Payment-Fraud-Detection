import os
import sqlite3
import pandas as pd

def setup_database():
    db_path = "payments.db"
    csv_path = "data/raw_transactions.csv"
    
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Please run scripts/generate_data.py first.")
        return
        
    # Connect to SQLite (creates the file if not exists)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Drop existing table if any
    cursor.execute("DROP TABLE IF EXISTS transactions;")
    
    # Create the transactions table
    cursor.execute("""
        CREATE TABLE transactions (
            transaction_id VARCHAR PRIMARY KEY,
            user_id VARCHAR NOT NULL,
            transaction_amount DECIMAL(10, 2) NOT NULL,
            transaction_type VARCHAR NOT NULL,
            payment_mode VARCHAR NOT NULL,
            device_type VARCHAR NOT NULL,
            device_location VARCHAR NOT NULL,
            timestamp DATETIME NOT NULL,
            timestamp_epoch INTEGER NOT NULL,
            fraud_label INTEGER NOT NULL
        );
    """)
    
    # Create B-Tree indexes on user_id and timestamp_epoch for window functions
    # (SQLite indexes are B-Tree by default)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_user_timestamp ON transactions(user_id, timestamp_epoch);")
    
    conn.commit()
    print("Database table and indexes created successfully.")
    
    # Load CSV using pandas and write to sqlite table
    df = pd.read_csv(csv_path)
    df.to_sql("transactions", conn, if_exists="append", index=False)
    
    # Verify count
    cursor.execute("SELECT COUNT(*) FROM transactions;")
    count = cursor.fetchone()[0]
    print(f"Successfully loaded {count} transactions into payments.db.")
    
    conn.close()

if __name__ == "__main__":
    setup_database()
