import sqlite3
import os

db_path = 'data/appliance.db'
if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    tables = ['data_all', 'data_mxl', 'data_mxr', 'data_mdl', 'data_mdr', 'predictions', 'raw_input_data', 'transformed_data', 'feedback_corrections', 'ground_truth_data']
    for t in tables:
        try:
            cursor.execute(f'ALTER TABLE {t} ADD COLUMN quadrant TEXT')
            print(f'Added quadrant to {t}')
        except sqlite3.OperationalError as e:
            print(f'Skipped {t}: {e}')
    
    # Also remove unique constraint from predictions if possible (SQLite is tricky with this)
    # But for now, just adding the column is the priority.
    
    conn.commit()
    conn.close()
else:
    print('Database not found')
