"""Create Round22 QA helpers without modifying earlier evidence scripts."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'qa/check_notebook_round21.py';s=p.read_text(encoding='utf-8').replace('four byte-restoration','five byte-restoration').replace('==104','==108').replace('==4','==5').replace('round21_bytes','round22_bytes')
(ROOT/'qa/check_notebook_round22.py').write_text(s,encoding='utf-8')
s=(ROOT/'qa/render_report21_pdf.py').read_text(encoding='utf-8').replace('report_v21','report_v22')
(ROOT/'qa/render_report22_pdf.py').write_text(s,encoding='utf-8')
s=(ROOT/'qa/check_report_v21.py').read_text(encoding='utf-8').replace('round19','round21').replace("current=ROOT/'qa/report_v21';old=ROOT/'qa/report_v19'","current=ROOT/'qa/report_v22';old=ROOT/'qa/report_v21'").replace('>=53','>=55').replace('number<=49','number<=52')
(ROOT/'qa/check_report_v22.py').write_text(s,encoding='utf-8')
print('Prepared dedicated Round22 notebook and report QA helpers.')
