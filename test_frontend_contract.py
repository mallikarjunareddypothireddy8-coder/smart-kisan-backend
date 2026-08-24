from __future__ import annotations

import base64
from pathlib import Path

import requests

image_path = Path('/tmp/sample_crop.jpg')
payload = {
    'image': 'data:image/jpeg;base64,' + base64.b64encode(image_path.read_bytes()).decode('ascii'),
    'lang': 'en',
}
response = requests.post('http://127.0.0.1:8000/crop-health', json=payload, timeout=60)
print(response.status_code)
print(response.text[:1600])
response.raise_for_status()
body = response.json()
assert body['result']['disease']['suggestions'][0]['details']['treatment']
assert body['prediction']['isRealResult'] is True
print('frontend_contract_ok')
