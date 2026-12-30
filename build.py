"""Bundle the demo in one offline HTML file without external dependencies."""
from pathlib import Path
import json

src=Path('web')
doc=(src/'index.html').read_text()
model=json.dumps(json.loads((src/'model.json').read_text()),ensure_ascii=False,
                 separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
for name in ('engine','app'):
    doc=doc.replace('/*'+name.upper()+'*/',(src/(name+'.js')).read_text())
Path('demo.html').write_text(doc.replace('/*WEIGHTS*/',model))
