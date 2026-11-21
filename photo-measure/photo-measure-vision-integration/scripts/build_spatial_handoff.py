from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1] / 'docs/SPATIAL_HANDOFF.md')
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'docs/Diamond_Spatial_Measurement_Inspection_Handoff_0_2_0.docx')
parser.add_argument('--title', default='Diamond Spatial Measurement and Inspection Handoff')
parser.add_argument('--subject', default='Calibrated moving camera reconstruction and Diamond Vision Engine integration')
parser.add_argument('--footer-label', default='Diamond Spatial 0.2.0')
args = parser.parse_args()
SOURCE, OUTPUT = args.source, args.output
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin, sec.bottom_margin = Inches(.68), Inches(.68)
sec.left_margin, sec.right_margin = Inches(.75), Inches(.75)
sec.header_distance, sec.footer_distance = Inches(.25), Inches(.28)

def font(style, name='Calibri', size=11, bold=False):
    style.font.name=name; style.font.size=Pt(size); style.font.bold=bold
    style.font.color.rgb=RGBColor(0,0,0)
    rpr=style.element.get_or_add_rPr()
    for child in list(rpr):
        if child.tag==qn('w:color'): child.attrib.pop(qn('w:themeColor'),None)
    rf=rpr.find(qn('w:rFonts'))
    if rf is not None:
        for key in ('ascii','hAnsi','eastAsia','cs'): rf.set(qn('w:'+key),name)
        for key in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'): rf.attrib.pop(qn('w:'+key),None)

for name in ('Normal','Body Text','List Paragraph','List Bullet','List Number'):
    s=doc.styles[name];font(s)
    s.paragraph_format.space_after=Pt(6)
    s.paragraph_format.line_spacing=1.10
    s.paragraph_format.widow_control=True
font(doc.styles['Title'],size=23,bold=True)
doc.styles['Title'].paragraph_format.space_after=Pt(8)
for name,size in [('Heading 1',15),('Heading 2',12)]:
    s=doc.styles[name];font(s,size=size,bold=True)
    s.paragraph_format.space_before=Pt(14 if name=='Heading 1' else 10)
    s.paragraph_format.space_after=Pt(6)
    s.paragraph_format.keep_with_next=True
    s.paragraph_format.keep_together=True
    s.paragraph_format.line_spacing=1.05
for name in ('Title','Subtitle','Heading 1','Heading 2','Header','Footer'):
    style=doc.styles[name]
    if name not in ('Title','Heading 1','Heading 2'):font(style,size=9 if name in ('Header','Footer') else 11)
    ppr=style.element.find(qn('w:pPr'))
    if ppr is not None:
        for child in list(ppr):
            if child.tag==qn('w:pBdr'): ppr.remove(child)
code=doc.styles.add_style('Source Code',1)
font(code,name='Liberation Mono',size=9.5)
code.paragraph_format.left_indent=Inches(.12)
code.paragraph_format.space_before=Pt(5)
code.paragraph_format.space_after=Pt(9)
code.paragraph_format.line_spacing=1.1
code.paragraph_format.keep_together=True

# Page numbers help a developer discuss a multi-page handoff.
footer=sec.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
run=footer.add_run(args.footer_label + '  |  ');run.font.size=Pt(8.5)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE')
footer._p.append(field)
doc.core_properties.title=args.title
doc.core_properties.subject=args.subject
doc.core_properties.author='Photo Measure'
doc.core_properties.keywords='Photo Measure, Diamond Mobile, Vision Engine, developer handoff'

def hyperlink(p,text,url):
    link=OxmlElement('w:hyperlink');link.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=OxmlElement('w:r');pr=OxmlElement('w:rPr')
    color=OxmlElement('w:color');color.set(qn('w:val'),'173B5E');pr.append(color)
    underline=OxmlElement('w:u');underline.set(qn('w:val'),'single');pr.append(underline)
    r.append(pr);t=OxmlElement('w:t');t.text=text;r.append(t);link.append(r);p._p.append(link)

def inline(p,text):
    # This source uses Markdown links and occasional inline code/bold.
    pattern=r'(\[[^\]]+\]\(https?://[^)]+\)|`[^`]+`|\*\*[^*]+\*\*)'
    for part in re.split(pattern,text):
        if not part:continue
        m=re.fullmatch(r'\[([^\]]+)\]\((https?://[^)]+)\)',part)
        if m:hyperlink(p,m.group(1),m.group(2))
        elif part.startswith('`'):
            r=p.add_run(part[1:-1]);r.font.name='Consolas';r.font.size=Pt(10)
        elif part.startswith('**'):p.add_run(part[2:-2]).bold=True
        else:p.add_run(part)

def table(rows):
    n=len(rows[0]);t=doc.add_table(rows=1,cols=n)
    t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    widths=([2.5,4.5] if n==2 else [1.55,2.7,2.75] if n==3 else [7.0/n]*n)
    if rows[0]==['Component','Revision']:widths=[2.6,4.4]
    for col,w in zip(t.columns,widths):col.width=Inches(w)
    for i,row in enumerate(rows):
        cells=t.rows[0].cells if i==0 else t.add_row().cells
        for j,txt in enumerate(row):
            cell=cells[j];cell.width=Inches(widths[j]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            props=cell._tc.get_or_add_tcPr()
            margins=OxmlElement('w:tcMar')
            for side,val in [('top',85),('bottom',85),('left',100),('right',100)]:
                e=OxmlElement('w:'+side);e.set(qn('w:w'),str(val));e.set(qn('w:type'),'dxa');margins.append(e)
            props.append(margins)
            borders=OxmlElement('w:tcBorders')
            for side in ['top','left','bottom','right']:
                e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'5');e.set(qn('w:color'),'D9D9D9');borders.append(e)
            props.append(borders)
            if i==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E7EFF5');props.append(shade)
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.05
            inline(p,txt)
            for r in p.runs:r.font.size=Pt(10.5);r.bold=(i==0);r.font.color.rgb=RGBColor(0,0,0)
        trpr=t.rows[i]._tr.get_or_add_trPr()
        noSplit=OxmlElement('w:cantSplit');trpr.append(noSplit)
        if i==0:
            repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)

lines=SOURCE.read_text().splitlines();i=0;pending_pagebreak=False;in_license=False
while i<len(lines):
    s=lines[i].strip()
    if not s:i+=1;continue
    if s=='<!-- pagebreak -->':
        pending_pagebreak=True;i+=1;continue
    figure=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',s)
    if figure:
        figure_path=(SOURCE.parent/figure.group(2)).resolve()
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        run=p.add_run();run.add_picture(str(figure_path),width=Inches(6.95))
        for node in run._r.iter(qn('wp:docPr')):node.set('descr',figure.group(1))
        p=doc.add_paragraph(figure.group(1));p.paragraph_format.space_after=Pt(8)
        for run in p.runs:run.font.size=Pt(9);run.italic=True
        i+=1;continue
    if s.startswith('```'):
        i+=1;block=[]
        while i<len(lines) and not lines[i].startswith('```'):block.append(lines[i]);i+=1
        p=doc.add_paragraph(style='Source Code');r=p.add_run('\n'.join(block));r.font.name='Liberation Mono';r.font.size=Pt(9.5);i+=1;continue
    if s.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].strip().startswith('|'):
            row=[x.strip() for x in lines[i].strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?',v) for v in row):rows.append(row)
            i+=1
        table(rows);continue
    if s.startswith('# '):
        p=doc.add_paragraph(style='Title');inline(p,s[2:])
        if pending_pagebreak:p.paragraph_format.page_break_before=True;pending_pagebreak=False
        if s.startswith('# Appendix: Proposed License'):in_license=True
        i+=1;continue
    if s.startswith('## '):
        p=doc.add_paragraph(style='Heading 1');inline(p,s[3:]);i+=1;continue
    if s.startswith('### '):
        p=doc.add_paragraph(style='Heading 2');inline(p,s[4:]);i+=1;continue
    if s.startswith('- '):
        p=doc.add_paragraph(style='List Bullet');inline(p,s[2:]);i+=1;continue
    if re.match(r'^\d+\. ',s):
        if in_license:
            p=doc.add_paragraph(style='Heading 2');inline(p,s);i+=1;continue
        p=doc.add_paragraph(style='List Number');inline(p,re.sub(r'^\d+\. ','',s));i+=1;continue
    if in_license and re.match(r'^\([a-z]\) ',s):
        buf=[s];i+=1
        while i<len(lines) and lines[i].strip() and not re.match(r'^\([a-z]\) ',lines[i].strip()):
            buf.append(lines[i].strip());i+=1
        p=doc.add_paragraph();p.paragraph_format.left_indent=Inches(.15);inline(p,' '.join(buf));continue
    buf=[s];i+=1
    while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','```','- ')):
        buf.append(lines[i].strip());i+=1
    p=doc.add_paragraph();inline(p,' '.join(buf))
    if p.text.startswith('Version '):
        for r in p.runs:r.font.size=Pt(10)
        p.paragraph_format.space_after=Pt(10)

OUTPUT.parent.mkdir(parents=True,exist_ok=True)
doc.save(OUTPUT)
print(OUTPUT)
print('Words:',len(SOURCE.read_text().split()))
