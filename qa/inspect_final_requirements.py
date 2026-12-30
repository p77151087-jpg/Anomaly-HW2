from pathlib import Path
import zipfile,xml.etree.ElementTree as ET,json,sys
sys.stdout.reconfigure(encoding='utf-8')
from docx import Document
r=Path(__file__).resolve().parents[1];source=Path('C:/成大專案/AI 異常偵測作業/2026_AD_Homework.pptx')
with zipfile.ZipFile(source) as z:
    paths=sorted((n for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')),key=lambda n:int(Path(n).stem[5:]))
    for n in paths:
        root=ET.fromstring(z.read(n));text='\n'.join(x.text or '' for x in root.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}t'))
        print(n+'\n'+text+'\n')
with zipfile.ZipFile('C:/成大專案/AI 異常偵測作業/AD_HW2_Sample.zip') as z:print('SAMPLE NOTEBOOKS:',[n for n in z.namelist() if n.endswith('.ipynb')])
nb=json.loads((r/'submission/AD_HW2.ipynb').read_text(encoding='utf-8'))
print('EXISTING NOTEBOOK:',len(nb['cells']),'cells')
for i,c in enumerate(nb['cells']):
    text=''.join(c['source']);print(i,c['cell_type'],len(text),'execution',c.get('execution_count'),'\n'+text[:750])
doc=Document(r/'submission/AD_HW2_Report_唐懷毅_P77151087.docx')
print('EXISTING REPORT:',len(doc.paragraphs),'paragraphs',len(doc.tables),'tables')
for p in doc.paragraphs:
    if p.style.name.startswith(('Heading','Title')):print(p.style.name,p.text)
