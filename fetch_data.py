"""Fetch and authenticate the public packet-sequence inputs."""
import hashlib,json,urllib.request
from pathlib import Path

def main():
 root=Path(__file__).resolve().parent;m=json.loads((root/'input_manifest.json').read_text())
 for f in m['files']:
  p=root/f['path'];p.parent.mkdir(parents=True,exist_ok=True)
  if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256']:
   print('Verified',f['path']);continue
  data=urllib.request.urlopen(f['url'],timeout=120).read()
  if hashlib.sha256(data).hexdigest()!=f['sha256']:raise ValueError('Input checksum mismatch: '+f['path'])
  p.write_bytes(data);print('Downloaded and verified',f['path'])
 (root/'results').mkdir(exist_ok=True)
if __name__=='__main__':main()
