"""Freeze the pre-registration: writes its SHA-256 to prereg/LOCK. After this, evaluate --sealed is allowed (once)."""
import hashlib, os, sys, time

P = "prereg/PREREGISTRATION.md"
txt = open(P, encoding="utf-8").read()
if "A COMPLETER" in txt.upper().replace("À", "A").replace("É", "E"):
    sys.exit("PREREGISTRATION.md still contains 'À COMPLÉTER' fields.")
if os.path.exists("prereg/LOCK"):
    sys.exit("Already locked.")
h = hashlib.sha256(open(P, "rb").read()).hexdigest()
open("prereg/LOCK", "w").write(f"{h} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
print("locked", h, "\nCommit/upload PREREGISTRATION.md + LOCK (e.g. OSF or a dated git tag) BEFORE opening the sealed set.")
