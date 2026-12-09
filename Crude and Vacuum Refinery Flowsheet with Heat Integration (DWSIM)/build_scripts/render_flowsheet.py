"""Render the saved flowsheet with DWSIM's own unit icons, split into readable sheets -> Flowsheet.pdf (vector) + sheets/*.png

usage: render_flowsheet.py [model.dwxmz]
"""
import sys, os, math
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FILE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "Crude_Vacuum_Refinery_HeatIntegrated.dwxmz")
sys.path.insert(0, HERE)
from dwlib import *
import clr
clr.AddReference("SkiaSharp")
from SkiaSharp import (SKBitmap, SKCanvas, SKColor, SKColors, SKImage, SKEncodedImageFormat, SKPaint, SKPaintStyle, SKDocument,
                       SKFileWStream, SKTypeface, SKFontStyle, SKFont, SKTextAlign, SKRect, SKPoint)

SHEET_W, SCALE = None, 1.0             # SHEET_W = None -> the whole flowsheet on one page; a number splits it into sheets of that width
BLUE = SKColor(0x2E, 0x6D, 0xA4)
INK = SKColor(0x22, 0x2B, 0x38)

fs = Automation3().LoadFlowsheet2(FILE)
objs = list(fs.GetSurface().DrawingObjects)
sim = {o.GraphicObject.Tag: o.GetAsObject().GetType().Name for o in fs.SimulationObjects.Values}
x0 = min(g.X for g in objs) - 60; x1 = max(g.X + g.Width for g in objs) + 60
y0 = min(g.Y for g in objs) - 80; y1 = max(g.Y + g.Height for g in objs) + 80
if SHEET_W is None:
    SHEET_W = x1 - x0
n = int(math.ceil((x1 - x0) / SHEET_W))
pw = int(SHEET_W * SCALE)
def page_h(k):
    ya, yb = sheet_bounds(k)
    return int((yb - ya + 50) * SCALE)

line = SKPaint(); line.Color = BLUE; line.IsAntialias = True; line.Style = SKPaintStyle.Stroke; line.StrokeWidth = 1.0
arrow = SKPaint(); arrow.Color = BLUE; arrow.IsAntialias = True; arrow.Style = SKPaintStyle.Fill
ptag = SKPaint(); ptag.Color = INK; ptag.IsAntialias = True; ptag.TextSize = 8.5; ptag.TextAlign = SKTextAlign.Center
ptag.Typeface = SKTypeface.FromFamilyName("Arial", SKFontStyle.Bold)
pstr = SKPaint(); pstr.Color = SKColor(0x4A, 0x5A, 0x70); pstr.IsAntialias = True; pstr.TextSize = 6.5; pstr.TextAlign = SKTextAlign.Center
phead = SKPaint(); phead.Color = INK; phead.IsAntialias = True; phead.TextSize = 13
border = SKPaint(); border.Color = SKColor(0x99, 0xA6, 0xB5); border.Style = SKPaintStyle.Stroke; border.StrokeWidth = 0.8


def conn_pts(g):
    ins = [(c.Position.X, c.Position.Y) for c in g.InputConnectors]
    outs = [(c.Position.X, c.Position.Y) for c in g.OutputConnectors]
    return ins, outs


def draw_links(cv):
    for g in objs:
        for oc in g.OutputConnectors:
            if not (oc.IsAttached and oc.AttachedConnector is not None):
                continue
            h = oc.AttachedConnector.AttachedTo
            sx, sy = oc.Position.X, oc.Position.Y
            ex, ey = None, None
            for ic in h.InputConnectors:
                if ic.IsAttached and ic.AttachedConnector is not None and ic.AttachedConnector.AttachedFrom is not None \
                        and ic.AttachedConnector.AttachedFrom.Tag == g.Tag:
                    ex, ey = ic.Position.X, ic.Position.Y
                    break
            if ex is None:
                ex, ey = h.X, h.Y + h.Height / 2
            mx = sx + max(8.0, (ex - sx) / 2.0) if ex > sx else sx + 10.0
            if ex > sx + 16:
                pts = [(sx, sy), (mx, sy), (mx, ey), (ex, ey)]
            else:                                   # feedback: go around
                pts = [(sx, sy), (sx + 10, sy), (sx + 10, ey - 30), (ex - 10, ey - 30), (ex - 10, ey), (ex, ey)]
            for (a, b), (c, d) in zip(pts[:-1], pts[1:]):
                cv.DrawLine(float(a), float(b), float(c), float(d), line)
            ax, ay = pts[-1]
            # arrow head pointing right/along last segment
            px, py = pts[-2]
            dx, dy = ax - px, ay - py
            L = math.hypot(dx, dy) or 1.0
            ux, uy = dx / L, dy / L
            path = [(ax, ay), (ax - 5 * ux - 2.5 * uy, ay - 5 * uy + 2.5 * ux), (ax - 5 * ux + 2.5 * uy, ay - 5 * uy - 2.5 * ux)]
            from SkiaSharp import SKPath
            p = SKPath(); p.MoveTo(*[float(v) for v in path[0]]); p.LineTo(*[float(v) for v in path[1]]); p.LineTo(*[float(v) for v in path[2]]); p.Close()
            cv.DrawPath(p, arrow)


def sheet_bounds(k):
    ox = x0 + k * SHEET_W
    vis = [g for g in objs if ox - 20 < g.X < ox + SHEET_W]
    if not vis:
        return y0, y1
    return min(g.Y for g in vis) - 60, max(g.Y + g.Height for g in vis) + 60


def wrap(text, width=18):
    words, lines, cur = text.replace("/", "/ ").split(), [], ""
    for w in words:
        if cur and len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return lines[:3]


def draw_sheet(cv, k):
    ox = x0 + k * SHEET_W
    ya, yb = sheet_bounds(k)
    cv.Clear(SKColors.White)
    cv.Save()
    cv.Scale(float(SCALE), float(SCALE))
    cv.DrawText(("Crude and Vacuum Refinery with Heat Integration" + ("   |   Sheet %d of %d" % (k + 1, n) if n > 1 else "")), 12.0, 18.0, phead)
    cv.Translate(float(-ox), float(-ya + 36))
    cv.ClipRect(SKRect(float(ox), float(ya), float(ox + SHEET_W), float(yb)))
    for g in objs:
        if g.X + g.Width < ox or g.X > ox + SHEET_W:
            continue
        g.Draw(cv)
        stream = sim.get(g.Tag, "") in ("MaterialStream", "EnergyStream")
        if stream:
            for i, ln in enumerate(wrap(g.Tag, 22)):
                cv.DrawText(ln, float(g.X + g.Width / 2), float(g.Y + g.Height + 8 + 7 * i), pstr)
        else:
            for i, ln in enumerate(wrap(g.Tag)):
                cv.DrawText(ln, float(g.X + g.Width / 2), float(g.Y + g.Height + 11 + 9 * i), ptag)
    cv.Restore()
    cv.DrawRect(SKRect(2.0, 2.0, float(pw - 2), float(ph - 2)), border)


os.makedirs(os.path.join(ROOT, "sheets"), exist_ok=True)
doc = SKDocument.CreatePdf(os.path.join(ROOT, "Flowsheet.pdf"))
for k in range(n):
    ph = page_h(k)
    c = doc.BeginPage(float(pw), float(ph))
    draw_sheet(c, k)
    doc.EndPage()
    if n > 1:                                   # PNG copies only when split into sheets
        bmp = SKBitmap(pw, ph); cv = SKCanvas(bmp)
        draw_sheet(cv, k)
        data = SKImage.FromBitmap(bmp).Encode(SKEncodedImageFormat.Png, 92)
        open(os.path.join(ROOT, "sheets", "sheet_%d.png" % (k + 1)), "wb").write(bytes(data.ToArray()))
doc.Close()
print("sheets:", n, "page pt:", pw, ph)



