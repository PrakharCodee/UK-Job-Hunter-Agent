from fpdf import FPDF

t = open('reports/Cover_Letter_General.md', encoding='utf-8').read().strip().split('\n\n')
head = t[0].split('\n')
pdf = FPDF(format='A4')
pdf.set_margins(22, 22, 22)
pdf.add_page()
pdf.set_font('Helvetica', 'B', 19)
pdf.cell(0, 9, head[0], new_x='LMARGIN', new_y='NEXT')
pdf.set_font('Helvetica', '', 10)
pdf.set_text_color(70, 70, 70)
pdf.cell(0, 6, head[1], new_x='LMARGIN', new_y='NEXT')
y = pdf.get_y() + 1
pdf.line(22, y, 188, y)
pdf.ln(8)
pdf.set_text_color(30, 30, 30)
pdf.set_font('Helvetica', '', 11)
for p in t[1:]:
    pdf.multi_cell(0, 6, p.replace('\n', ' ') if not p.startswith('Kind') else p, new_x='LMARGIN', new_y='NEXT')
    pdf.ln(3)
pdf.output('reports/Cover_Letter_General.pdf')
import pypdf
print('pages', len(pypdf.PdfReader('reports/Cover_Letter_General.pdf').pages))
