import requests
import time

IPCAM_URL  = "http://10.231.184.138:8080/shot.jpg"  
SERVER_URL = "http://localhost:5000/image"   

INTERVAL = 5  

def capture_and_send():
    while True:
        try:
            resp = requests.get(IPCAM_URL, timeout=5)
            if resp.status_code != 200:
                print(f'[CAM] IP Webcam error: {resp.status_code}')
                time.sleep(INTERVAL)
                continue

            img_bytes = resp.content
            print(f'[CAM] Captured {len(img_bytes)} bytes')

            r = requests.post(
                SERVER_URL,
                data=img_bytes,
                headers={'Content-Type': 'image/jpeg'},
                timeout=15
            )
            print(f'[CAM] POST status={r.status_code} | {r.json()}')

        except Exception as e:
            print(f'[CAM] Error: {e}')

        time.sleep(INTERVAL)

if __name__ == '__main__':
    print(f'[CAM] Starting — grabbing from {IPCAM_URL}')
    print(f'[CAM] Sending to {SERVER_URL}')
    capture_and_send()