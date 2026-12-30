import time
from app import app

client = app.test_client()
assert client.get('/').status_code == 200
info = client.get('/api/model')
assert info.status_code == 200
assert info.json['parameters'] == 14585856
start = time.perf_counter()
response = client.post('/api/story', json={
    'prompt': 'A little fox found a red kite in the garden.',
    'max_tokens': 100, 'seed': 42
})
assert response.status_code == 200, response.get_data(as_text=True)
assert response.json['story'].startswith('A little fox found a red kite in the garden.')
assert len(response.json['story']) > 70
assert client.post('/api/story',json={'prompt':''}).status_code==400
print('PASS:', info.json)
print('Generation seconds:', round(time.perf_counter()-start,2))
print(response.json['story'])
