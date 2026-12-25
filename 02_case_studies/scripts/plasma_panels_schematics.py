"""Render the graphical abstract, workflow and submitted algorithm blocks."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import cairosvg
from IPython.display import display
from plasma_panels_workflow import workflow_svg


ROOT = Path(__file__).resolve().parents[1] / "inputs" / "schematics"
NS = "http://www.w3.org/2000/svg"


ET.register_namespace("", NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def graphical_abstract_svg():
    """Assemble the title, markers, connectors and labels in their source order."""
    original = ET.parse(ROOT / "TOC_Schematic.svg").getroot()
    canvas = ET.Element(original.tag, original.attrib)
    canvas.extend(original)
    return ET.tostring(canvas, encoding="utf-8")


def _run(command, work):
    result = subprocess.run(command, cwd=work, capture_output=True, timeout=90)
    if result.returncode:
        details = result.stdout[-1000:] + result.stderr[-1000:]
        raise RuntimeError(details.decode("utf-8", errors="replace"))
    return result.stdout


@lru_cache(maxsize=1)
def _typeset(source):
    """Use one temporary DVI for all five blocks. Keep vector output in memory."""
    preamble, body = source.split(r"\begin{document}")
    blocks = re.findall(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", body, re.S)
    if len(blocks) != 5:
        raise ValueError("Expected five algorithm environments")
    document = (preamble + r"\pagestyle{empty}\begin{document}" + "\n"
                + "\n\\clearpage\n".join(blocks) + r"\end{document}")
    with TemporaryDirectory() as work:
        Path(work, "algorithms.tex").write_text(document, encoding="utf-8")
        _run(["latex", "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape",
              "algorithms.tex"], work)
        return tuple(_run(["dvisvgm", "--stdout", "--no-fonts", f"--page={page}",
                           "algorithms.dvi"], work) for page in range(1, 6))


def algorithm_svg(number):
    """Read the algorithm environments directly from the supplied TeX source."""
    if number not in range(1, 6):
        raise ValueError("Algorithm number must be between 1 and 5")
    source = (ROOT / "pi-MetaboQC_pseudocode.tex").read_text(encoding="utf-8-sig")
    return _typeset(source)[number - 1]


def show_vector(svg, width=920):
    """Expose a single notebook output with a scalable view and PNG fallback."""
    root = ET.fromstring(svg)
    if root.findall(f".//{{{NS}}}image"):
        raise ValueError("Expected vector primitives only")
    x, y, w, h = map(float, root.attrib["viewBox"].split())
    if x != 0 or y != 0:
        # TeX outlines fit their content exactly. Pad the outer rules for display.
        x, y, w, h = x - 6, y - 6, w + 12, h + 12
        root.set("viewBox", f"{x} {y} {w} {h}")
    root.set("width", str(width))
    root.set("height", str(round(width * h / w, 2)))
    root.insert(0, ET.Element(f"{{{NS}}}rect", x=str(x), y=str(y), width=str(w),
                              height=str(h), fill="white"))
    # Notebook front ends can put every SVG in the same document.
    prefix = "panel-" + sha256(svg).hexdigest()[:10] + "-"
    for node in root.iter():
        for key, value in list(node.attrib.items()):
            if key == "id":
                node.set(key, prefix + value)
            elif key == "aria-labelledby":
                node.set(key, " ".join(prefix + name for name in value.split()))
            elif key.endswith("href") and value.startswith("#"):
                node.set(key, "#" + prefix + value[1:])
            elif "url(#" in value:
                node.set(key, value.replace("url(#", "url(#" + prefix))
    xml = ET.tostring(root, encoding="unicode")
    preview = cairosvg.svg2png(bytestring=xml.encode("utf-8"), output_width=2 * width)
    display({"image/svg+xml": xml, "image/png": preview}, raw=True,
            metadata={"image/png": {"width": width}})
