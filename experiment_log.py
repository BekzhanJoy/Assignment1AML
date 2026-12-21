import csv
import json
import os
from datetime import datetime

LOG_FILE = "experiments.csv"


def log_run(name, params, val_acc, seconds):
    is_new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["date", "name", "params", "val_acc", "seconds"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            name,
            json.dumps(params),
            round(val_acc, 4),
            round(seconds, 1),
        ])