import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_dataset(num_records=8000, num_users=500):
    np.random.seed(42)
    random.seed(42)
    
    # List of locations and devices
    locations = ["New York", "San Francisco", "Chicago", "Miami", "Los Angeles", "Seattle", "Houston", "Boston", "London", "Mumbai", "Tokyo", "Berlin"]
    devices = ["Mobile", "Tablet", "Desktop"]
    payment_modes = ["UPI", "Card", "NetBanking"]
    transaction_types = ["Payment", "Transfer"]
    
    # Initialize users with their home characteristics
    users = []
    for i in range(num_users):
        user_id = f"USR{1000 + i}"
        home_location = random.choice(locations[:8]) # Primary locations
        preferred_device = random.choice(devices)
        preferred_payment = random.choice(payment_modes)
        users.append({
            "user_id": user_id,
            "home_location": home_location,
            "preferred_device": preferred_device,
            "preferred_payment": preferred_payment,
            "devices_used": [preferred_device],
            "locations_used": [home_location]
        })
        
    start_date = datetime(2026, 7, 1, 0, 0, 0)
    
    # We will generate a pool of transactions, then sort them by timestamp
    transactions = []
    
    # First, generate normal transactions for all users
    # To reach ~8000 records, we can generate on average 15 transactions per user
    records_generated = 0
    txn_id_counter = 100001
    
    user_last_timestamp = {u["user_id"]: start_date + timedelta(days=random.uniform(0, 5)) for u in users}
    
    # Generate normal transactions
    while records_generated < 7700:
        # Pick a random user
        user = random.choice(users)
        u_id = user["user_id"]
        
        # Increment time since last transaction (12 hours to 4 days)
        last_t = user_last_timestamp[u_id]
        new_t = last_t + timedelta(days=random.uniform(0.5, 4), hours=random.uniform(0, 24), minutes=random.uniform(0, 60))
        user_last_timestamp[u_id] = new_t
        
        # Normal transaction features
        amount = round(float(np.random.exponential(scale=60.0) + 5.0), 2)
        tx_type = random.choice(transaction_types)
        # 80% chance of preferred payment mode, else other
        pay_mode = user["preferred_payment"] if random.random() < 0.8 else random.choice(payment_modes)
        dev_type = user["preferred_device"] if random.random() < 0.9 else random.choice(devices)
        dev_loc = user["home_location"] if random.random() < 0.95 else random.choice(locations)
        
        # Update user history
        if dev_type not in user["devices_used"]:
            user["devices_used"].append(dev_type)
        if dev_loc not in user["locations_used"]:
            user["locations_used"].append(dev_loc)
            
        transactions.append({
            "transaction_id": f"TX{txn_id_counter}",
            "user_id": u_id,
            "transaction_amount": amount,
            "transaction_type": tx_type,
            "payment_mode": pay_mode,
            "device_type": dev_type,
            "device_location": dev_loc,
            "timestamp": new_t.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_epoch": int(new_t.timestamp()),
            "fraud_label": 0
        })
        
        txn_id_counter += 1
        records_generated += 1
        
    # Generate fraudulent transactions (~300 cases, which is ~3.7% of 8000)
    # We want these to represent realistic fraud patterns that our features can catch
    fraud_generated = 0
    while fraud_generated < 300:
        # Pick a user (often pick active users)
        user = random.choice(users)
        u_id = user["user_id"]
        
        # Pattern 1: High velocity (multiple large transactions in a few minutes)
        # Pattern 2: Geographic shift (different location from home in a short time)
        # Pattern 3: New device + High amount
        pattern = random.choice([1, 2, 3])
        
        last_t = user_last_timestamp[u_id]
        
        if pattern == 1:
            # High velocity: 2 or 3 fraud transactions close together
            num_txs = random.choice([2, 3])
            curr_t = last_t + timedelta(hours=random.uniform(1, 12)) # some time since last legit txn
            
            for _ in range(num_txs):
                curr_t += timedelta(minutes=random.uniform(1, 15)) # very high velocity!
                amount = round(float(np.random.uniform(500.0, 3000.0)), 2) # high amount
                pay_mode = random.choice(["UPI", "NetBanking"]) # often digital/instant
                dev_type = random.choice(devices)
                dev_loc = random.choice(locations) # random location
                
                transactions.append({
                    "transaction_id": f"TX{txn_id_counter}",
                    "user_id": u_id,
                    "transaction_amount": amount,
                    "transaction_type": "Transfer",
                    "payment_mode": pay_mode,
                    "device_type": dev_type,
                    "device_location": dev_loc,
                    "timestamp": curr_t.strftime("%Y-%m-%d %H:%M:%S"),
                    "timestamp_epoch": int(curr_t.timestamp()),
                    "fraud_label": 1
                })
                txn_id_counter += 1
                fraud_generated += 1
            user_last_timestamp[u_id] = curr_t
            
        elif pattern == 2:
            # Geographic shift: transaction in different city very quickly
            prev_loc = user["home_location"]
            # New transaction from a far away location (e.g. London or Tokyo)
            new_loc = "London" if prev_loc != "London" else "Tokyo"
            # Time elapsed: 10 minutes (impossible travel velocity!)
            curr_t = last_t + timedelta(minutes=random.uniform(5, 20))
            amount = round(float(np.random.uniform(200.0, 1500.0)), 2)
            pay_mode = random.choice(payment_modes)
            dev_type = user["preferred_device"]
            
            transactions.append({
                "transaction_id": f"TX{txn_id_counter}",
                "user_id": u_id,
                "transaction_amount": amount,
                "transaction_type": "Payment",
                "payment_mode": pay_mode,
                "device_type": dev_type,
                "device_location": new_loc,
                "timestamp": curr_t.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_epoch": int(curr_t.timestamp()),
                "fraud_label": 1
            })
            txn_id_counter += 1
            fraud_generated += 1
            user_last_timestamp[u_id] = curr_t
            
        elif pattern == 3:
            # New device + High amount
            curr_t = last_t + timedelta(days=random.uniform(1, 3))
            # Pick a device type that is NOT preferred
            other_devices = [d for d in devices if d != user["preferred_device"]]
            new_dev = random.choice(other_devices)
            amount = round(float(np.random.uniform(800.0, 4500.0)), 2)
            pay_mode = random.choice(["NetBanking", "UPI"])
            
            transactions.append({
                "transaction_id": f"TX{txn_id_counter}",
                "user_id": u_id,
                "transaction_amount": amount,
                "transaction_type": "Transfer",
                "payment_mode": pay_mode,
                "device_type": new_dev,
                "device_location": user["home_location"],
                "timestamp": curr_t.strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp_epoch": int(curr_t.timestamp()),
                "fraud_label": 1
            })
            txn_id_counter += 1
            fraud_generated += 1
            user_last_timestamp[u_id] = curr_t
            
    # Convert to DataFrame
    df = pd.DataFrame(transactions)
    
    # Sort everything chronologically so that window functions operate over time correctly
    df = df.sort_values(by="timestamp_epoch").reset_index(drop=True)
    
    # Let's clean up transaction IDs to be sequential after sorting
    df["transaction_id"] = [f"TX{100001 + i}" for i in range(len(df))]
    
    # Check shape and fraud distribution
    total_records = len(df)
    fraud_count = df["fraud_label"].sum()
    fraud_pct = (fraud_count / total_records) * 100
    print(f"Generated {total_records} records.")
    print(f"Fraud count: {fraud_count} ({fraud_pct:.2f}%)")
    
    # Save to CSV
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/raw_transactions.csv", index=False)
    print("Saved to data/raw_transactions.csv")

if __name__ == "__main__":
    generate_dataset()
