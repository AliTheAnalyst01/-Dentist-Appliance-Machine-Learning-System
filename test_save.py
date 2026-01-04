import pandas as pd
import sqlite3
import os
from src.inference.backend import Local
import logging

# Setup logging to stdout
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('test')

backend = Local(logger=logger)

# Create dummy data
input_df = pd.DataFrame([{
    "global_height_mm": 8.1169,
    "lingual_height_mm": 5.3578,
    "lingual_contour_mm": 1.5993,
    "lingual_undercut_mm": -0.1332,
    "buccal_height_mm": 8.1169,
    "buccal_contour_mm": 4.6569,
    "buccal_undercut_mm": 0.9624,
    "tooth_label": "Test Tooth",
    "subject_id": "TEST_SUBJECT",
    "quadrant": "MXR"
}])

output = [{
    "offset": 0.07,
    "undercut": 7.0,
    "thickness": 1.1,
    "embrasure": 4.0
}]

print("Saving to backend...")
try:
    backend.save(input_df, output, quadrant="MXR")
    print("Save completed successfully (no exception)")
except Exception as e:
    print(f"Save FAILED with exception: {e}")

# Check counts
conn = sqlite3.connect('data/appliance.db')
cursor = conn.cursor()
tables = ['data_all', 'data_mxr']
for t in tables:
    cursor.execute(f"SELECT COUNT(*) FROM {t}")
    print(f"Count in {t}: {cursor.fetchone()[0]}")
conn.close()
