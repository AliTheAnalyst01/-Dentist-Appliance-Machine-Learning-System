import pandas as pd
import sqlite3
import os

db_path = 'data/appliance.db'
if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    print("Filesize:", os.path.getsize(db_path))
    tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)['name'].tolist()
    print("Tables:", tables)
    for t in ['data_all', 'data_mxl', 'data_mxr', 'predictions']:
        if t in tables:
            df = pd.read_sql_query(f"SELECT * FROM {t}", conn)
            print(f"Table {t} count: {len(df)}")
            if len(df) > 0:
                print(f"First row {t} UUID: {df['uuid'].iloc[0]}")
                print(f"First row {t} Quadrant: {df.get('quadrant', pd.Series([None])).iloc[0]}")
    conn.close()
else:
    print("DB not found")
