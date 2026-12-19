"""Simple load generator for the Auto Scaling test (run in AWS CloudShell).

    python3 load_test.py http://<ALB-DNS-name> 15
Sends parallel /predict_sample requests for N minutes and prints which instances answered.
"""
import collections
import json
import sys
import threading
import time
import urllib.request

URL = sys.argv[1].rstrip("/") + "/predict_sample?n=3000"
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 15
WORKERS = 40
stop_at = time.time() + 60 * MINUTES
seen, errors, lock = collections.Counter(), [0], threading.Lock()


def worker():
    while time.time() < stop_at:
        try:
            body = json.loads(urllib.request.urlopen(URL, timeout=30).read())
            with lock:
                seen[f"{body['instance']} ({body['availability_zone']})"] += 1
        except Exception:
            with lock:
                errors[0] += 1


threads = [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
for t in threads:
    t.start()
while time.time() < stop_at:
    time.sleep(30)
    with lock:
        print(time.strftime("%H:%M:%S"), dict(seen), "errors:", errors[0], flush=True)
