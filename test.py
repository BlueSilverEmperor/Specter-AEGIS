import urllib.request, urllib.error, json

p = {'subcarriers_per_tower': 3000, 'swarm_mode':'manual', 'manual_actions':[20,50,80]}
try:
    urllib.request.urlopen(urllib.request.Request('http://localhost:5000/api/config', data=json.dumps(p).encode(), headers={'Content-Type': 'application/json'}))
    res = urllib.request.urlopen('http://localhost:5000/api/step').read()
    print('SUCCESS')
except urllib.error.HTTPError as e:
    print('HTTP ERROR', e.code)
    html = e.read().decode('utf-8')
    with open('error.html', 'w') as f:
        f.write(html)
    print('Wrote error.html')
