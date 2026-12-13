"""Fetch pinned HELP source blobs and verify saved acquisition hashes."""
from pathlib import Path
import base64,hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
def main():
 manifest=json.loads((ROOT/'inputs/acquisition.json').read_text())
 for name,record in manifest['files'].items():
  dest=ROOT/'inputs/help'/name
  if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==record['sha256']:continue
  response=json.loads(subprocess.check_output(['gh','api',f'repos/HayeonLee/HELP/git/blobs/{record["git_blob"]}']))
  body=base64.b64decode(response['content']);assert hashlib.sha256(body).hexdigest()==record['sha256'],name
  dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(body)
 print('All pinned source blobs verified')
if __name__=='__main__':main()
