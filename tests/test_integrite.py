"""Contrôle des empreintes SHA-256 des sept fichiers de données d'origine."""
import json
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'SHA256_ORIGINAUX.json').read_text(encoding='utf-8'))
for path,expected in manifest.items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected, f'Fichier modifié : {path}'
    print('OK',path)
print(f'{len(manifest)}/{len(manifest)} fichiers identiques.')
