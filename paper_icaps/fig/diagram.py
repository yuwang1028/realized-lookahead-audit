"""Tiny scene DSL that emits the same diagram as editable draw.io XML and as
clean SVG (printed to vector PDF by headless Chrome). Visual language after
MIBURI (CVPR): thin strokes, pastel fills, colour = semantic role, no shadows.
Coordinates in px, 96 px = 1 in."""
import html, os, subprocess

INK = "#222222"; MUTED = "#6a6f76"; LINE = "#9aa0a6"
# role palettes: (fill, stroke)
ROLE = {"obs": ("#DDEFD9", "#6FA86B"),      # observation / perception (sender)
        "recv": ("#DCE8F7", "#5A86C5"),     # receiver world model / receiver side
        "msg": ("#F8DDE3", "#D27A8E"),      # candidate update / transmitted track
        "ctrl": ("#E7DFF5", "#8E72C0"),     # deployed controller
        "voc": ("#FBF1CC", "#D1B35A"),      # counterfactual value / decision
        "proxy": ("#EEEFF1", "#9AA0A6"),    # conventional sender-side proxy
        "react": ("#F8EBCC", "#C99A2E"),    # reactive instrument (amber)
        "gain": ("#FBF1CC", "#D1B35A"),     # foresight gain
        "learn": ("#E7DFF5", "#8E72C0"),    # learned world model
        "edge": ("#EEEFF1", "#6a6f76"),     # edge budget / hardware
        "plain": ("#FFFFFF", "#9AA0A6"),
        "panel": ("#FAFAFA", "#C9CDD2")}
FONT = "Helvetica, Arial, sans-serif"

class Scene:
    def __init__(self, w, h, name="diagram"):
        self.w, self.h, self.name = w, h, name; self.items = []; self.n = 0
    def _id(self): self.n += 1; return f"n{self.n}"
    # ---- primitives ----
    def box(self, x, y, w, h, label="", role="plain", r=6, dashed=False, fs=10, bold=False, color=INK, align="center", valign="middle", lw=1.0, fill=None, stroke=None):
        f, s = ROLE[role]; f = fill or f; s = stroke or s
        it = dict(kind="box", id=self._id(), x=x, y=y, w=w, h=h, label=label, fill=f, stroke=s, r=r, dashed=dashed, fs=fs, bold=bold, color=color, align=align, valign=valign, lw=lw)
        self.items.append(it); return it
    def ellipse(self, cx, cy, rx, ry, label="", role="plain", fs=9, fill=None, stroke=None, lw=1.0, color=INK, dashed=False):
        f, s = ROLE[role]; f = fill or f; s = stroke or s
        it = dict(kind="ellipse", id=self._id(), x=cx-rx, y=cy-ry, w=2*rx, h=2*ry, label=label, fill=f, stroke=s, fs=fs, lw=lw, color=color, dashed=dashed)
        self.items.append(it); return it
    def text(self, x, y, label, fs=10, color=INK, anchor="start", bold=False, italic=False, w=None):
        it = dict(kind="text", id=self._id(), x=x, y=y, label=label, fs=fs, color=color, anchor=anchor, bold=bold, italic=italic, w=w)
        self.items.append(it); return it
    def arrow(self, pts, dashed=False, color=INK, lw=1.0, head=True, label="", lfs=8.5, lcolor=None, start_head=False):
        it = dict(kind="arrow", id=self._id(), pts=pts, dashed=dashed, color=color, lw=lw, head=head, label=label, lfs=lfs, lcolor=lcolor or color, start_head=start_head)
        self.items.append(it); return it
    def chips(self, x, y, labels, role="msg", cw=26, ch=14, gap=4, fs=7.5):
        """row of small token/representation chips"""
        out = []
        for i, l in enumerate(labels):
            out.append(self.box(x + i*(cw+gap), y, cw, ch, l, role=role, r=3, fs=fs))
        return out
    # ---- geometry helpers ----
    @staticmethod
    def side(b, s, off=0.0):
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        return {"l": (x, y+h/2+off), "r": (x+w, y+h/2+off), "t": (x+w/2+off, y), "b": (x+w/2+off, y+h)}[s]
    # ---- SVG ----
    def svg(self):
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">',
             '<defs>']
        cols = {it["color"] for it in self.items if it["kind"] == "arrow"}
        for c in cols:
            cid = "m" + c.strip("#")
            o.append(f'<marker id="{cid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0.5 L10,5 L0,9.5 z" fill="{c}"/></marker>')
        o.append('</defs><rect width="100%" height="100%" fill="white"/>')
        def txt(x, y, label, fs, color, anchor, bold, italic, lh=1.2):
            lines = label.split("\n"); n = len(lines); y0 = y - (n-1)*fs*lh/2
            w = "700" if bold else "400"; st = "italic" if italic else "normal"
            ta = {"start": "start", "middle": "middle", "end": "end"}[anchor]
            s = f'<text x="{x}" y="{y0}" font-size="{fs}" fill="{color}" text-anchor="{ta}" font-weight="{w}" font-style="{st}" dominant-baseline="middle">'
            for i, l in enumerate(lines):
                s += f'<tspan x="{x}" dy="{0 if i==0 else fs*lh}">{html.escape(l)}</tspan>'
            return s + '</text>'
        for it in self.items:
            k = it["kind"]
            if k == "box":
                dash = ' stroke-dasharray="4,3"' if it["dashed"] else ""
                o.append(f'<rect x="{it["x"]}" y="{it["y"]}" width="{it["w"]}" height="{it["h"]}" rx="{it["r"]}" fill="{it["fill"]}" stroke="{it["stroke"]}" stroke-width="{it["lw"]}"{dash}/>')
                if it["label"]:
                    if it["align"] == "center": tx, an = it["x"]+it["w"]/2, "middle"
                    else: tx, an = it["x"]+8, "start"
                    ty = it["y"] + (it["h"]/2 if it["valign"] == "middle" else it["fs"]*0.9+6)
                    o.append(txt(tx, ty, it["label"], it["fs"], it["color"], an, it["bold"], False))
            elif k == "ellipse":
                dash = ' stroke-dasharray="4,3"' if it["dashed"] else ""
                o.append(f'<ellipse cx="{it["x"]+it["w"]/2}" cy="{it["y"]+it["h"]/2}" rx="{it["w"]/2}" ry="{it["h"]/2}" fill="{it["fill"]}" stroke="{it["stroke"]}" stroke-width="{it["lw"]}"{dash}/>')
                if it["label"]: o.append(txt(it["x"]+it["w"]/2, it["y"]+it["h"]/2, it["label"], it["fs"], it["color"], "middle", False, False))
            elif k == "text":
                o.append(txt(it["x"], it["y"], it["label"], it["fs"], it["color"], it["anchor"], it["bold"], it["italic"]))
            elif k == "arrow":
                pts = " ".join(f"{x},{y}" for x, y in it["pts"]); dash = ' stroke-dasharray="4,3"' if it["dashed"] else ""
                mk = f' marker-end="url(#m{it["color"].strip("#")})"' if it["head"] else ""
                ms = f' marker-start="url(#m{it["color"].strip("#")})"' if it["start_head"] else ""
                o.append(f'<polyline points="{pts}" fill="none" stroke="{it["color"]}" stroke-width="{it["lw"]}"{dash}{mk}{ms}/>')
                if it["label"]:
                    (x1, y1), (x2, y2) = it["pts"][0], it["pts"][-1]; mx, my = (x1+x2)/2, (y1+y2)/2 - 7
                    o.append(txt(mx, my, it["label"], it["lfs"], it["lcolor"], "middle", False, True))
        o.append("</svg>"); return "\n".join(o)
    # ---- draw.io ----
    def drawio(self):
        def esc(s): return html.escape(s.replace("\n", "<br>"), quote=True)
        o = [f'<mxfile host="app.diagrams.net"><diagram id="{self.name}" name="{self.name}"><mxGraphModel dx="0" dy="0" grid="1" gridSize="5" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.w}" pageHeight="{self.h}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>']
        for it in self.items:
            k = it["kind"]
            if k in ("box", "ellipse"):
                shape = "ellipse;" if k == "ellipse" else ("rounded=1;" if it["r"] else "rounded=0;")
                dash = "dashed=1;" if it["dashed"] else ""; bold = "fontStyle=1;" if it.get("bold") else ""
                al = "align=left;spacingLeft=6;" if it.get("align") == "left" else "align=center;"
                va = "verticalAlign=top;spacingTop=2;" if it.get("valign") == "top" else "verticalAlign=middle;"
                style = f'{shape}whiteSpace=wrap;html=1;fillColor={it["fill"]};strokeColor={it["stroke"]};strokeWidth={it["lw"]};fontSize={it["fs"]};fontColor={it["color"]};fontFamily=Helvetica;{dash}{bold}{al}{va}arcSize=12;'
                o.append(f'<mxCell id="{it["id"]}" value="{esc(it["label"])}" style="{style}" vertex="1" parent="1"><mxGeometry x="{it["x"]}" y="{it["y"]}" width="{it["w"]}" height="{it["h"]}" as="geometry"/></mxCell>')
            elif k == "text":
                al = {"start": "left", "middle": "center", "end": "right"}[it["anchor"]]; w = it["w"] or max(60, 6*it["fs"]*max(len(l) for l in it["label"].split("\n"))*0.55)
                x = it["x"] if al == "left" else (it["x"]-w/2 if al == "center" else it["x"]-w)
                n = len(it["label"].split("\n")); h = it["fs"]*1.3*n + 4
                st = (("fontStyle=1;" if it["bold"] else "") + ("fontStyle=2;" if it["italic"] else "")).replace("fontStyle=1;fontStyle=2;", "fontStyle=3;")
                style = f'text;html=1;align={al};verticalAlign=middle;strokeColor=none;fillColor=none;fontSize={it["fs"]};fontColor={it["color"]};fontFamily=Helvetica;whiteSpace=wrap;{st}'
                o.append(f'<mxCell id="{it["id"]}" value="{esc(it["label"])}" style="{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{it["y"]-h/2}" width="{w}" height="{h}" as="geometry"/></mxCell>')
            elif k == "arrow":
                dash = "dashed=1;" if it["dashed"] else ""; ea = "endArrow=block;endFill=1;" if it["head"] else "endArrow=none;"
                sa = "startArrow=block;startFill=1;" if it["start_head"] else ""
                style = f'edgeStyle=none;{ea}{sa}strokeColor={it["color"]};strokeWidth={it["lw"]};{dash}fontSize={it["lfs"]};fontColor={it["lcolor"]};fontFamily=Helvetica;fontStyle=2;html=1;'
                pts = it["pts"]; mid = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
                geo = f'<mxGeometry relative="1" as="geometry"><mxPoint x="{pts[0][0]}" y="{pts[0][1]}" as="sourcePoint"/><mxPoint x="{pts[-1][0]}" y="{pts[-1][1]}" as="targetPoint"/>' + (f'<Array as="points">{mid}</Array>' if mid else "") + '</mxGeometry>'
                o.append(f'<mxCell id="{it["id"]}" value="{esc(it["label"])}" style="{style}" edge="1" parent="1">{geo}</mxCell>')
        o.append('</root></mxGraphModel></diagram></mxfile>'); return "\n".join(o)
    # ---- export ----
    def save(self, stem, outdir=None):
        outdir = outdir or os.path.dirname(os.path.abspath(__file__))
        svg = self.svg(); open(os.path.join(outdir, f"{stem}.svg"), "w").write(svg)
        open(os.path.join(outdir, "drawio", f"{stem}.drawio"), "w").write(self.drawio())
        # vector PDF via headless Chrome at the exact page size (px -> pt at 0.75)
        wpt, hpt = self.w*0.75, self.h*0.75
        htmlp = os.path.join(outdir, f".{stem}_print.html")
        open(htmlp, "w").write(f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{wpt}pt {hpt}pt;margin:0}} html,body{{margin:0;padding:0;width:{self.w}px;height:{self.h}px;overflow:hidden}} svg{{display:block}}</style></head><body>{svg}</body></html>')
        pdf = os.path.join(outdir, f"{stem}.pdf")
        subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=5000", f"--window-size={self.w},{self.h}", f"--print-to-pdf={pdf}", "file://" + htmlp], capture_output=True)
        os.remove(htmlp); print("wrote", stem, "(svg, drawio, pdf)")
