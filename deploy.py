"""
CyberGuard AI - Deploy with ngrok
Starts Flask server and creates a public HTTPS tunnel
"""
import subprocess
import sys
import time
import threading

def run_flask():
    subprocess.run([sys.executable, "app.py"])

# Start Flask in background thread
print("=" * 55)
print("  CyberGuard AI - Public Deployment via ngrok")
print("=" * 55)
print("[1/3] Starting Flask server in background...")
flask_thread = threading.Thread(target=run_flask, daemon=True)
flask_thread.start()

# Wait for Flask to boot
time.sleep(18)

print("[2/3] Creating public ngrok tunnel...")
try:
    from pyngrok import ngrok, conf

    # Start tunnel on port 5000
    public_url = ngrok.connect(5000, "http")
    
    print("\n" + "=" * 55)
    print("  CYBERGUARD AI IS LIVE ON THE INTERNET!")
    print("=" * 55)
    print(f"\n  PUBLIC URL: {public_url}")
    print(f"\n  Share this link with ANYONE to access the app.")
    print(f"  This link works on any device, any network.")
    print("\n  Press CTRL+C to stop the server.")
    print("=" * 55)

    # Keep alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
        ngrok.kill()

except Exception as e:
    print(f"\n[ERROR] ngrok tunnel failed: {e}")
    print("\nngrok requires a free account token. Follow these steps:")
    print("  1. Go to https://ngrok.com/signup and create a FREE account")
    print("  2. After login, go to https://dashboard.ngrok.com/get-started/your-authtoken")
    print("  3. Copy your authtoken")
    print("  4. Run this command in terminal:")
    print("     ngrok config add-authtoken YOUR_TOKEN_HERE")
    print("  5. Then run: python deploy.py again")
