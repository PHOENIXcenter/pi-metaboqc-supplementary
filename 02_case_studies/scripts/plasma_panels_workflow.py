"""Figure 1 adapted from Figures/Fig1/build_fig1.py for in-memory display."""
from collections import Counter
from html import escape
from pathlib import Path
import re
import tomllib
from xml.etree import ElementTree as ET

from matplotlib.font_manager import findfont, FontProperties
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[1] / 'inputs'


def workflow_svg():
    """Check the plasma configuration and assemble the two workflow columns."""
    WHITE, INK, GRAY, LIGHT, BLUE, RED, PURPLE = (
        "#ffffff", "#151515", "#666666", "#fafafa", "#0070c0", "#c00000", "#7030a0"
    )
    NS = "http://www.w3.org/2000/svg"
    ET.register_namespace("", NS)
    elements = []
    add = elements.append

    def box(x, y, w, h, stroke=GRAY, fill=LIGHT, r=5, sw=1.15, dash=None):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" stroke="{stroke}" fill="{fill}" stroke-width="{sw}"{dash_attr}/>')

    def write(x, y, label, size=15, bold=False, color=INK, anchor="start"):
        add(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(label)}</text>')

    def center(x, y, label, size=15, bold=False, color=INK):
        write(x, y, label, size, bold, color, "middle")

    def line(d, color=GRAY, arrow=False, dash=None, sw=1.2):
        marker = f' marker-end="url(#arrow-{color[1:]})"' if arrow else ""
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{marker}{dashed}/>')

    icon_counts = Counter()

    def icon(asset, x, y, size, label):
        path = ROOT / "schematics" / "icons" / (asset + ".svg")
        root = ET.parse(path).getroot()
        icon_counts[asset] += 1
        prefix = f"icon-{asset.lower()}-{icon_counts[asset]}"
        ids = {e.attrib["id"]: f'{prefix}-{e.attrib["id"]}' for e in root.iter() if "id" in e.attrib}
        for e in root.iter():
            for key, value in list(e.attrib.items()):
                if key == "id":
                    e.set(key, ids[value])
                elif value.startswith("#") and key.rsplit("}", 1)[-1] == "href":
                    e.set(key, "#" + ids.get(value[1:], value[1:]))
                elif "url(#" in value:
                    e.set(key, re.sub(r"url\(#([^)]*)\)", lambda match: f"url(#{ids.get(match[1], match[1])})", value))
        root.attrib.update(id=prefix, x=str(x), y=str(y), width=str(size), height=str(size), **{"aria-hidden":"true"})
        title = ET.Element(f"{{{NS}}}title")
        title.text = label
        root.insert(0, title)
        add(ET.tostring(root, encoding="unicode"))

    def badge(x, y, label, color=BLUE):
        add(f'<circle cx="{x}" cy="{y}" r="9" stroke="{color}" fill="{WHITE}" stroke-width="1.15"/>')
        center(x, y + 4, label, 12, True, color)


    cfg = tomllib.loads((ROOT / 'configs/pi-metaboqc/pipeline_parameters.toml').read_text(encoding='utf-8-sig'))
    filters = cfg["FeatureFilter"]
    for field, expected in dict(mv_global_tol=.7, batch_absence_policy="exclude",
            mv_group_tol=.5, mv_qc_tol=.3, mnar_group_mv_tol=.8, mnar_qc_mv_tol=.2,
            mnar_intensity_pct=.1, blank_qc_ratio_tol=.2, qc_rsd_tol=.3,
            rescued_qc_rsd_policy="evaluate", missingness_diagnostics=True).items():
        assert filters[field] == expected, field
    assert cfg["MissingValueImputer"]["imputation_policy"] == "role_aware"
    fonts = [ImageFont.truetype(findfont(FontProperties(family=['Arial','Liberation Sans'], weight=w), fallback_to_default=False), 500)
             for w in ('normal', 'bold')]
    def width(t, sz, bold=False):
        return fonts[int(bold)].getlength(t) * sz/500

    def label(cx, cy, text, size=14.2, bold=False, color=INK, limit=None, asset=None, scale=21):
        tw = width(text, size, bold)
        iw = scale+5 if asset else 0
        if limit and tw+iw > limit:
            raise ValueError(f"{text!r} requires {tw+iw:.1f} units, limit {limit}")
        if asset:
            icon(asset, round(cx-(tw+iw)/2, 2), cy-scale/2, scale, text)
        center(cx+iw/2, round(cy+size*.34,2), text, size, bold, color)

    def block(x, y, w, h, title, lines=(), *, color=INK, ts=15.6, size=14.2,
              step=17.2, gap=4.2, asset=None, scale=21, pad=9):
        th=max(ts,scale if asset else 0)
        bh=size+(len(lines)-1)*step if lines else 0
        top=y+(h-th-(bh+gap if lines else 0))/2
        label(x+w/2, top+th/2, title, ts, True, color, w-2*pad, asset, scale)
        for i,t in enumerate(lines):
            label(x+w/2,top+th+gap+size/2+i*step,t,size,limit=w-2*pad)

    def arrow(x,y,end,color=INK):
        line(f"M{x} {y}V{end-1}",color,True,sw=1.25)

    def group(identity):
        add(f'<g id="{identity}">')

    def end():
        add('</g>')

    def panel(x, letter, title, w):
        write(x,29,letter,22,True)
        write(x+28,29,title,18.5,True)
        assert width(title,18.5,True)+28 < w
        line(f"M{x} 37h{w}", "#949494",sw=.7)

    # Draw the workflow rules and box borders at ≥0.5 pt at their final size.
    original_box, original_line = box, line
    def box(x,y,w,h,stroke=GRAY,fill=LIGHT,r=5,sw=1.15,dash=None):
        original_box(x,y,w,h,stroke,fill,r,max(sw,1) if stroke!='none' else sw,dash)

    def line(d,color=GRAY,arrow=False,dash=None,sw=1.2):
        original_line(d,color,arrow,dash,max(sw,1))

    W,H=1000,775
    PB,PR,PL='#f2f8fd','#fff5f5','#f7f7f7'
    add(f'<svg xmlns="{NS}" width="503pt" height="{H*.503:.3f}pt" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">')
    add('<title id="title">π-MetaboQC workflow and feature filtering</title>')
    add('<desc id="desc">A shows processing, automatic method selection, monitoring and traceable outputs. B shows missingness routing, independent distribution annotation and filtering after signal correction.</desc>')
    add('<defs>')
    for c in (INK,GRAY,BLUE,RED,PURPLE):
        add(f'<marker id="arrow-{c[1:]}" markerWidth="7" markerHeight="7" refX="6.8" refY="3.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L7,3.5 L0,7z" fill="{c}"/></marker>')
    add('</defs>')
    box(0,0,W,H,'none',WHITE,0)
    group('workflow')
    panel(14,'A','Workflow and quality assessment',468)
    panel(507,'B','Feature routing and quality filtering',479)

    for x,w,t,d in [(14,149,'Intensity matrix','Features × injections'),(171,164,'Sample metadata','Type, batch, order, group'),(343,139,'Configuration',None)]:
        box(x,48,w,57,GRAY,WHITE)
        if d: block(x,48,w,57,t,[d],ts=15.6,size=13.5,pad=5)
        else:
            label(x+w/2,63,t,15.6,True)
            icon('light-toml-svgrepo-com',x+w/2-25,73,20,'TOML')
            icon('json-file-svgrepo-com',x+w/2+5,73,20,'JSON')
    line('M88.5 105V115H412.5V105M253 105V115',GRAY)
    arrow(331,115,130,BLUE)
    # Monitor the pipeline after each stage.
    box(14,130,145,500,RED,PR,7)
    block(14,140,145,58,'Assessment',['After each stage'],asset='1F50D',scale=20,ts=14.8,size=13.4,pad=4)
    for y,t,desc in [
        (220,'Feature variation',['QC-RSD and', 'Sample-RSD']),
        (312,'QC consistency',['Within- and between-', 'batch correlations']),
        (404,'Sample structure',['PCA and', 'batch effects']),
        (496,'Outlier detection',['Samples and', 'reference features'])]:
        box(22,y,129,64,RED,WHITE,4,.8)
        block(22,y,129,64,t,desc,ts=13.9,size=12.5,step=15,gap=4,pad=4)
    line('M86.5 630V651H126V667',RED,True)
    for y,h,a,t,body,auto,ref in [
        (130,56,'2699','Dataset construction',['Validate and align inputs'],None,False),
        (201,60,'1F5D1','Missing-value filtering',['Screen injections and route features'],None,True),
        (276,87,'2696','Signal correction',['Adjust drift and batch shifts'],'QC validation and structure',False),
        (378,60,'1F5D1','Quality filtering',['Blank/QC ratio and QC-RSD checks'],None,True),
        (453,80,'1F9E9','Imputation',['Fill missing intensities by role'],'Recovery and structure',False),
        (548,82,'1F4CF','Normalization',['Align intensity distributions'],'QC alignment and structure',False)]:
        x,w=180,302
        box(x,y,w,h,BLUE,WHITE,6,1.25)
        block(x,y,w,h-(28 if auto else 0),t,body,asset=a,scale=20,ts=15.6,size=13.5,gap=2.5)
        if auto:
            box(x+9,y+h-29,w-18,22,'#a0a0a0',PB,3,1)
            label(x+67,y+h-18,'AUTO selection',12.1,True,BLUE,111,'1F3AF',15)
            line(f'M{x+125} {y+h-27}v18','#a0a0a0',sw=1)
            label(x+209,y+h-18,auto,12.2,limit=158)
        if ref: badge(x+w-15,y+14,'B')
        line(f'M180 {y+h/2}H160',RED,True,sw=1.05)
    for a,b in ((186,201),(261,276),(363,378),(438,453),(533,548),(630,667)):
        arrow(331,a,b,BLUE)
    box(14,667,468,88,PURPLE,WHITE,7)
    block(14,669,468,31,'Traceable outputs',asset='1F4C2',scale=22,ts=15.7)
    for x,w,t,d,a in [(23,134,'Reports','Markdown and PDF','1F4D1'),(165,139,'Dashboards','Stage-level diagnostics','1F4CA'),(312,161,'Data and audit trails','Matrices and decisions','1F5C3')]:
        box(x,704,w,42,'#8a8a8a',WHITE,4,.9)
        block(x,705,w,41,t,[d],asset=a,scale=15,ts=13.6,size=12.2,gap=3,pad=4)
    end()

    group('feature-filtering')
    box(507,48,479,707,GRAY,WHITE,7,1.05)

    # Main flow and diagnostic annotation share the input only.
    box(523,62,447,34,GRAY,PL,5)
    block(523,62,447,34,'Features after sample screening')
    arrow(657,96,113,BLUE)
    line('M891 96V113',GRAY,True,dash='5 3')

    box(522,114,270,73,BLUE,PB,5)
    block(522,114,270,73,'Feature coverage check',
          ['Overall missingness within limit',
           '≥1 QC or study detection per evaluable batch',
           'If grouped, adequate detection in ≥1 group'],
          ts=15.1,size=12.4,step=14,gap=3,pad=5)
    line('M657 187V205',BLUE)
    line('M657 205H610',GRAY,True)
    label(639,197,'Fail',12.4,color=GRAY)
    box(522,193,86,24,GRAY,PL,4,1)
    block(522,193,86,24,'Exclude',ts=13.4)
    arrow(657,205,228,BLUE)
    label(682,215,'Pass',12.4,color=BLUE)

    box(807,114,163,188,GRAY,PL,5,1,'5 4')
    block(807,117,163,24,'Distribution diagnostics',ts=13.45,pad=4)
    for y,t,d in [
            (146,'Prescreen all features',['Study samples']),
            (198,'Truncated KS / Cucconi',['Eligible features only']),
            (250,'Annotation only',['Tested and untested'])]:
        box(813,y,151,40,'#949494',WHITE,4,1)
        block(813,y,151,40,t,d,ts=12.65,size=12,step=13,gap=2,pad=3)
    for a,b in ((186,198),(238,250)):
        arrow(888.5,a,b,GRAY)

    # Rescue takes priority over routine coverage.
    box(522,228,270,85,RED,PR,5)
    label(657,242,'Meets either rescue rule?',15.1,True,limit=260)
    label(657,262,'High missingness in another study group',12.6,limit=260)
    line('M542 278H640 M674 278H772','#e9baba',sw=1)
    label(657,278,'OR',12.1,True,RED)
    label(657,296,'High QC missingness + low median QC signal',12.3,limit=260)
    arrow(657,313,341,BLUE)
    label(674,330,'No',12.4,color=BLUE)
    line('M777 313V333H888.5V422',RED,True)
    label(829,324,'Yes',12.4,color=RED)

    box(522,342,270,49,BLUE,PB,5)
    block(522,342,270,49,'Routine coverage met?',
          ['Adequate QC coverage required if ungrouped'],
          ts=15.1,size=12.6,step=14.5,gap=3,pad=5)
    arrow(565,391,422,GRAY)
    label(583,404,'No',12.4,color=GRAY)
    arrow(706,391,422,BLUE)
    label(728,404,'Yes',12.4,color=BLUE)
    box(522,422,86,36,GRAY,PL,4,1)
    block(522,422,86,36,'Exclude',ts=13.5)
    box(626,422,160,31,BLUE,PB,5)
    block(626,422,160,31,'R-route',color=BLUE,ts=15)
    box(807,422,163,31,RED,PR,5)
    block(807,422,163,31,'S-route',color=RED,ts=15)

    # Route labels are retained through the common stages.
    line('M706 453V470H888.5V453',GRAY)
    arrow(746.5,470,482,BLUE)
    box(614,483,265,30,BLUE,WHITE,5)
    block(614,483,265,30,'Signal correction',ts=14.9,asset='2696',scale=17)
    arrow(746.5,513,528,BLUE)
    box(614,529,265,30,BLUE,PB,5)
    block(614,529,265,30,'Blank/QC ratio check',ts=14.9)
    line('M879 544H911',GRAY,True)
    label(896,534,'Fail',12.3,color=GRAY)
    box(912,532,58,24,GRAY,PL,4,1)
    block(912,532,58,24,'Exclude',ts=12.9,pad=3)
    arrow(746.5,559,581,BLUE)
    label(805,570,'Pass or no blanks',12.4,color=BLUE)
    box(614,582,265,30,BLUE,PB,5)
    block(614,582,265,30,'QC-RSD check',ts=14.9)

    # Only an undefined QC-RSD sends retained features down different rules.
    line('M746.5 612V622',BLUE)
    line('M710 622H580V646',GRAY,True)
    line('M746.5 622H710V646',BLUE,True)
    line('M746.5 622H790V687',GRAY)
    line('M790 655H800',BLUE,True)
    line('M790 687H800',RED,True)
    label(624,634,'Above limit',12.5,color=GRAY)
    label(750,634,'Within limit',12.5,color=BLUE)
    label(874,633,'Unavailable',12.5,color=GRAY)
    box(522,647,116,32,GRAY,PL,4,1)
    block(522,647,116,32,'Exclude',ts=13.6)
    box(652,647,116,32,BLUE,PB,4,1)
    block(652,647,116,32,'Retain',ts=13.6)
    box(801,644,169,22,BLUE,PB,4,1)
    block(801,644,169,22,'R-route → Exclude',color=BLUE,ts=13.5,pad=4)
    box(801,670,169,35,RED,PR,4,1)
    block(801,670,169,35,'S-route → Retain and flag',['QC precision unverified'],color=RED,
          ts=13.1,size=12.5,gap=2.5,pad=4)
    line('M710 679V714H885.5V705',GRAY)
    arrow(746.5,714,725,BLUE)
    box(614,725,265,24,BLUE,WHITE,4,1)
    block(614,725,265,24,'Imputation',ts=14.5,asset='1F9E9',scale=16)
    end()
    add('</svg>')
    svg='\n'.join(elements).encode('utf-8')
    root=ET.fromstring(svg)
    ids=[n.attrib['id'] for n in root.iter() if 'id' in n.attrib]
    assert len(ids)==len(set(ids))
    assert not root.findall(f'.//{{{NS}}}image')
    return svg
