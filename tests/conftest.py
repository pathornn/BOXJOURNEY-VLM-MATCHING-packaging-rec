import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # ให้ import src ได้เมื่อรัน pytest จาก root ของ repo
