"""Draw every texture and caption (HTML/SVG -> PNG, so Hebrew and mixed AI/VPN text are laid out by a real browser).

  ml/.venv/Scripts/python docs/play/video-blender/textures.py      # -> tex/*.png
No photos: everything is drawn here. The "unwanted" pictures are colour blurs only, never a figure.
"""
import base64
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
TEX = HERE / "tex"
FONTS = HERE.parent / "video-remotion/public/fonts"
BRAND = "עיניי"  # working name (spec 8.1): change it here only


def b64(p, mime):
    return f"data:{mime};base64," + base64.b64encode(Path(p).read_bytes()).decode()


CSS = "".join(f"@font-face{{font-family:P;font-weight:{w};src:url({b64(FONTS / f'ibm_plex_sans_hebrew_{n}.ttf', 'font/ttf')})}}"
              for n, w in (("regular", 400), ("medium", 500), ("semibold", 600), ("bold", 700)))
CSS += "*{margin:0;box-sizing:border-box}body{font-family:P;direction:rtl;background:transparent;overflow:hidden}svg{display:block}"
ICON = b64(HERE.parent / "video/icon_alpha.png", "image/png")

LAND = """<defs><linearGradient id=s x2=0 y2=1><stop stop-color=#2b6fd6 /><stop offset=.45 stop-color=#ff9d6b /><stop offset=.7 stop-color=#ffd98a /></linearGradient>
<linearGradient id=l x2=0 y2=1><stop stop-color=#ffc27a /><stop offset=1 stop-color=#1d5a8c /></linearGradient></defs>
<rect width=900 height=1125 fill=url(#s) /><circle cx=600 cy=520 r=95 fill=#fff3c9 /><circle cx=600 cy=520 r=170 fill=#fff3c9 opacity=.25 />
<path d="M0 640L190 400 330 560 520 330 720 600 900 440V800H0z" fill=#7a5a9a /><path d="M520 330L455 410 505 430 540 400 590 425z M190 400L140 463 190 480 235 452z" fill=#ffe9dc />
<path d="M0 700Q240 560 470 690T900 640V820H0z" fill=#3d4f83 /><rect y=780 width=900 height=345 fill=url(#l) />
<g fill=#fff3c9 opacity=.55><rect x=520 y=810 width=160 height=9 rx=5 /><rect x=555 y=850 width=100 height=8 rx=4 /><rect x=490 y=895 width=210 height=9 rx=5 /><rect x=560 y=950 width=90 height=8 rx=4 /></g>
<g fill=#142a45><path d="M80 1000l70-260 70 260zM170 1040l55-200 55 200zM10 1050l50-190 50 190z"/><path d="M0 1000Q220 950 420 1060T900 1040V1125H0z"/></g>"""
CAKE = """<rect width=900 height=1125 fill=#ffd3c2 /><circle cx=450 cy=520 r=430 fill=#ffe4d6 /><ellipse cx=450 cy=905 rx=360 ry=58 fill=#fff /><ellipse cx=450 cy=890 rx=330 ry=42 fill=#f0dcd2 />
<rect x=190 y=600 width=520 height=290 rx=34 fill=#8a4b32 /><rect x=190 y=700 width=520 height=42 fill=#ffe9d2 /><rect x=190 y=800 width=520 height=30 fill=#ffe9d2 />
<path d="M190 640q0-60 60-60h400q60 0 60 60v30q-20 60-50 0-25-30-45 30-30 70-60-10-25-30-50 20-30 60-60-10-25-30-50 15-30 65-60-15-25-25-50 25-45 55-95-15z" fill=#fff6ee />
<g fill=#e5304f><circle cx=280 cy=560 r=36 /><circle cx=390 cy=550 r=38 /><circle cx=510 cy=550 r=38 /><circle cx=620 cy=560 r=36 /></g>
<g><rect x=328 y=400 width=20 height=150 rx=8 fill=#4aa3ff /><rect x=440 y=370 width=20 height=170 rx=8 fill=#ffb02e /><rect x=556 y=400 width=20 height=150 rx=8 fill=#46c08a /></g>
<g fill=#ffb02e><path d="M338 330q34 50 0 68-34-18 0-68zM450 298q34 50 0 68-34-18 0-68zM566 330q34 50 0 68-34-18 0-68z"/></g>"""


def person(x, y, k, skin, hair, dress, long=0, beard=0):
    return (f"<g transform='translate({x} {y}) scale({k})'><path d='M-120 420V190Q-120 95 0 95T120 190V420z' fill='{dress}'/><rect x=-28 y=50 width=56 height=62 rx=24 fill='{skin}' />"
            + (f"<path d='M-86 0Q-96 -100 0 -100T86 0V95Q60 120 48 60H-48Q-60 120 -86 95z' fill='{hair}'/>" if long else "")
            + f"<ellipse cx=0 cy=0 rx=68 ry=78 fill='{skin}'/><path d='M-72 -8Q-78 -98 0 -98T72 -8Q50 -52 0 -52T-72 -8z' fill='{hair}'/>"
            + (f"<path d='M-66 12Q-60 98 0 100T66 12Q40 40 0 38T-66 12z' fill='{hair}'/>" if beard else "")
            + "<circle cx=-24 cy=0 r=7 fill=#2a2030 /><circle cx=24 cy=0 r=7 fill=#2a2030 /><path d='M-22 32Q0 52 22 32' stroke=#a33d3d stroke-width=7 fill=none stroke-linecap=round /></g>")


FAMILY = ("<rect width=900 height=1125 fill=#bfe3d0 /><circle cx=700 cy=230 r=110 fill=#fff0b8 /><path d='M0 640Q230 480 480 600T900 560V1125H0z' fill=#7cc39a /><path d='M0 830Q300 720 900 840V1125H0z' fill=#58a97f />"
          + person(290, 500, 1.35, "#e9b48f", "#4a3328", "#2f5f9e", beard=1) + person(600, 530, 1.28, "#f0c3a0", "#6b3f2a", "#c4546a", long=1)
          + person(445, 800, .95, "#efbd98", "#54382a", "#f2b233") + person(720, 850, .8, "#f0c3a0", "#7a4a2e", "#8567c4", long=1) + person(190, 870, .78, "#e9b48f", "#3f2c22", "#3fa39a"))
COFFEE = """<rect width=900 height=1125 fill=#2f6f73 /><circle cx=450 cy=590 r=350 fill=#fff /><circle cx=450 cy=590 r=300 fill=#e9eef0 /><path d="M700 480q160-10 150 110t-160 110" stroke=#fff stroke-width=52 fill=none />
<circle cx=450 cy=590 r=235 fill=#fff /><circle cx=450 cy=590 r=208 fill=#a9683c /><path d="M450 730C250 610 320 460 400 480q40 10 50 60 10-50 50-60c80-20 150 130-50 250z" fill=#fbe6cd />
<path d="M450 660c-90-60-60-120-25-112q20 5 25 32 5-27 25-32c35-8 65 52-25 112z" fill=#a9683c /><g fill=#6b3d22><ellipse cx=130 cy=170 rx=46 ry=30 transform="rotate(30 130 170)"/><ellipse cx=240 cy=110 rx=46 ry=30 transform="rotate(-20 240 110)"/><ellipse cx=760 cy=1010 rx=46 ry=30 transform="rotate(-35 760 1010)"/></g>"""


def flower(x, y, r, c):
    return "".join(f"<ellipse cx={x} cy={y - r} rx={r * .55} ry={r} fill='{c}' transform='rotate({a} {x} {y})'/>" for a in range(0, 360, 45)) + f"<circle cx={x} cy={y} r={r * .5} fill=#ffcf3f />"


FLOWERS = ("<rect width=900 height=1125 fill=#cfe6ff /><g stroke=#3f9a5c stroke-width=18 fill=none><path d='M450 1000Q430 700 450 430M450 1000Q330 760 230 600M450 1000Q580 780 680 580M450 1000Q380 850 370 740M450 1000Q540 860 560 760'/></g>"
           + flower(450, 370, 125, "#ff6f91") + flower(225, 560, 100, "#ffffff") + flower(690, 540, 105, "#9a7bff") + flower(365, 700, 80, "#ffa04d") + flower(565, 730, 84, "#ff8fb0")
           + "<path d='M290 860H610L560 1125H340z' fill=#f7f3ea /><path d='M290 860H610L600 910H300z' fill=#e2d8c4 />")
NEWS = """<rect width=900 height=1125 fill=#f6f3ec /><rect x=60 y=70 width=780 height=120 rx=14 fill=#1c3f73 /><foreignObject x=60 y=70 width=780 height=120><div xmlns="http://www.w3.org/1999/xhtml" style="font:700 78px/120px P;color:#fff;text-align:center">חדשות היום</div></foreignObject>
<rect x=60 y=230 width=780 height=400 rx=14 fill=#8fc4ea /><path d="M60 560L260 380 400 500 560 340 840 580V616q0 14-14 14H74q-14 0-14-14z" fill=#4f8f6a /><circle cx=690 cy=320 r=46 fill=#fff2b0 />
<g fill=#2b2b33><rect x=60 y=670 width=780 height=38 rx=10 /><rect x=300 y=728 width=540 height=38 rx=10 /></g><g fill=#b9b4a8><rect x=470 y=810 width=370 height=20 rx=9 /><rect x=470 y=850 width=370 height=20 rx=9 /><rect x=470 y=890 width=370 height=20 rx=9 /><rect x=470 y=930 width=370 height=20 rx=9 /><rect x=560 y=970 width=280 height=20 rx=9 /><rect x=60 y=810 width=370 height=20 rx=9 /><rect x=60 y=850 width=370 height=20 rx=9 /><rect x=60 y=890 width=370 height=20 rx=9 /><rect x=60 y=930 width=370 height=20 rx=9 /><rect x=150 y=970 width=280 height=20 rx=9 /></g>"""


def art(body, w=900, h=1125, vb="0 0 900 1125"):
    return f"<svg xmlns='http://www.w3.org/2000/svg' width={w} height={h} viewBox='{vb}' preserveAspectRatio='xMidYMid slice'>{body}</svg>"


def blur(w, h, cols, k=1.0):
    """An abstract 'cannot tell what it is' picture: large soft colour spots, nothing else."""
    pos = [(30, 25), (72, 38), (40, 66), (78, 82), (15, 88)]
    g = ",".join(f"radial-gradient(circle at {x}% {y}%, {c} 0%, transparent {int(46 * k)}%)" for (x, y), c in zip(pos, cols))
    dots = "radial-gradient(rgba(255,255,255,.10) 1.6px, transparent 2px) 0 0/11px 11px"
    q = min(w, h) * .2
    eye = (f"<svg style='position:absolute;left:50%;top:50%;transform:translate(-50%,-50%)' width={q * 1.5} height={q * 1.5} viewBox='0 0 24 24' fill=none stroke=#fff stroke-width=1.5 stroke-linecap=round opacity=.9>"
           "<path d='M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z'/><circle cx=12 cy=12 r=3 /><path d='M4 4l16 16'/></svg>")
    return f"<div style='position:relative;width:{w}px;height:{h}px;background:{dots},{g},{cols[-1]}'><div style='position:absolute;inset:0;box-shadow:inset 0 0 {int(q)}px rgba(255,255,255,.35)'></div>{eye}</div>"


ROSE = ["#ff8fa8", "#ffb48a", "#d9487c", "#8c2f6e", "#ff9f7a", "#b8436f"]
AMBER = ["#ffb27a", "#ff7d6b", "#c74a5c", "#7e3355", "#ffc58f", "#b5505a"]
PLUM = ["#e58ad0", "#ff9aa0", "#a14bb0", "#5d2f86", "#ffb0b8", "#8f3f96"]

S = "<div style='position:relative;width:900px;height:1900px;overflow:hidden;background:{bg};color:{fg}'>{b}</div>"


def at(x, y, w, h, inner="", st=""):
    return f"<div style='position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;overflow:hidden;{st}'>{inner}</div>"


def bar(c="#111"):
    return at(50, 28, 800, 60, f"<div style='display:flex;justify-content:space-between;direction:ltr;font:600 36px P;color:{c}'><span>9:41</span><span>▮▮▮</span></div>")


def post(y, name, pic, col):
    return (at(760, y, 100, 100, "", f"border-radius:50%;background:{col}") + at(300, y + 22, 440, 60, name, "font:600 42px P")
            + at(30, y + 130, 840, 840, art(pic, 840, 840), "border-radius:36px")
            + at(600, y + 1000, 260, 60, "<span style='color:#ff4d6d'>♥</span> 128", "font:500 44px P;color:#555"))


FEED = S.format(bg="#fbfcff", fg="#1b2333", b=bar() + at(30, 100, 840, 90, "הפיד שלי", "font:700 62px P") + post(230, "הטיול לצפון", LAND, "#ffb36b") + post(1340, "יום הולדת!", CAKE, "#7cc39a"))


def bub(x, y, w, t, mine):
    return at(x, y, w, 104, t, f"border-radius:36px;padding:22px 34px;font:500 42px P;background:{'#cfe9ff' if mine else '#fff'};box-shadow:0 3px 8px #0002")


CHAT = S.format(bg="#e6ecf5", fg="#1b2333", b=at(0, 0, 900, 230, "", "background:#1c3f73") + bar("#fff") + at(740, 110, 96, 96, "", "border-radius:50%;background:#ffcf6b") + at(240, 124, 470, 80, "חברים מהעבודה", "font:600 50px P;color:#fff")
                + bub(330, 280, 530, "מי בא לארוחה היום?", 0) + bub(40, 420, 420, "אני! מה מביאים?", 1) + at(200, 560, 660, 740, blur(660, 740, AMBER), "border-radius:40px")
                + bub(40, 1340, 470, "אביא עוגה וקפה", 1) + bub(420, 1480, 440, "מעולה, נתראה ב־8", 0) + at(40, 1740, 820, 110, "הודעה", "border-radius:55px;background:#fff;padding:26px 44px;font:400 42px P;color:#99a"))
REEL = S.format(bg="#000", fg="#fff", b=at(0, 0, 900, 1900, blur(900, 1900, PLUM, 1.1)) + bar("#fff")
                + at(50, 1560, 90, 330, "♥<br>✦<br>➤", "font:600 74px/104px P;text-align:center") + at(300, 1630, 550, 170, "סרטון קצר<br><span style='font:400 40px P'>החליקו לסרטון הבא</span>", "font:600 50px P")
                + at(50, 1850, 800, 10, "<div style='width:42%;height:100%;background:#fff'></div>", "background:#fff5;border-radius:5px"))
LOGO = S.format(bg="radial-gradient(circle at 50% 46%,#1c4a94 0%,#0a1a38 48%,#040812 100%)", fg="#fff",
                b=f"<img src='{ICON}' style='position:absolute;left:50px;top:440px;width:800px'>" + at(0, 1200, 900, 220, BRAND, "font:700 170px P;text-align:center"))


def cover(w, h):
    q = min(w, h) * .62
    return (f"<div style='position:relative;width:{w}px;height:{h}px;background:radial-gradient(circle at 50% 42%,#24477f,#13284c 75%)'>"
            f"<img src='{ICON}' style='position:absolute;left:{(w - q) / 2}px;top:{(h - q) / 2}px;width:{q}px'></div>")


def bubble(t, ans):
    bg = "linear-gradient(135deg,#2f7bff,#1746a8)" if ans else "linear-gradient(135deg,#ffffff,#dfe9fa)"
    return f"<div style='width:1450px;height:640px;background:{bg};color:{'#fff' if ans else '#12264a'};display:flex;align-items:center;justify-content:center;text-align:center;font:700 {150 if len(t) < 18 else 112}px/1.25 P;padding:0 90px'>{t}</div>"


def cap(t, size=92, w=1000, extra=""):
    return (f"<div style='width:{w}px;padding:24px 20px 34px;text-align:center;font:700 {size}px/1.18 P;color:#fff;text-shadow:0 4px 26px #020814cc,0 1px 3px #0009;text-wrap:balance'>{t}{extra}</div>")


HI = "<span style='color:#7cc0ff'>{}</span>"
CAPS = {
    "c1": cap("הטלפון מלא בדברים טובים."),
    "c2": cap("ולפעמים מגיעה גם תמונה שלא רציתם לראות.", 84),
    "c3": cap(f"ה־{HI.format('AI')} של {BRAND} מזהה אותה ומכסה."),
    "c3b": cap(f"{HI.format('רק אותה.')}", 120),
    "c3c": cap("מכסה את התמונה,<br>לא חוסם את האפליקציה", 80),
    "c4": cap("אתם בוחרים כמה לסנן."),
    "c5": cap(f"ה־{HI.format('AI')} רץ בתוך הטלפון."),
    "c5b": cap("שום תמונה לא יוצאת ממנו."),
    "c7": cap("שומרים על העיניים,<br>בלי לוותר על הטלפון.", 88),
    "c7b": cap(f"{BRAND} · סינון תמונות ב־{HI.format('AI')}<br>Google Play", 60),
}
PLANE = "<svg xmlns='http://www.w3.org/2000/svg' width=400 height=400 viewBox='0 0 24 24'><rect width=24 height=24 fill=#0c2a5c /><path d='M20.5 15.2v-1.7l-7-4.3V4.6c0-.8-.7-1.5-1.5-1.5s-1.5.7-1.5 1.5v4.6l-7 4.3v1.7l7-2.1v4.6l-1.8 1.3v1.4l3.3-.9 3.3.9V19l-1.8-1.3v-4.6z' fill=#bfe0ff /></svg>"


def flat(t, w, h, size, bg, fg):
    return f"<div style='width:{w}px;height:{h}px;background:{bg};color:{fg};display:flex;align-items:center;justify-content:center;font:700 {size}px P'>{t}</div>"


OUT = {f"card_{n}": art(a) for n, a in (("land", LAND), ("cake", CAKE), ("family", FAMILY), ("news", NEWS), ("coffee", COFFEE), ("flowers", FLOWERS))}
OUT |= {"fog_rose": blur(900, 1125, ROSE), "fog_amber": blur(900, 1125, AMBER), "fog_plum": blur(900, 1125, PLUM), "cover_card": cover(900, 1125), "cover_chat": cover(660, 740), "cover_reel": cover(900, 1500),
        "scr_feed": FEED, "scr_chat": CHAT, "scr_reel": REEL, "scr_logo": LOGO, "q1": bubble("צריך VPN?", 0), "a1": bubble("לא.", 1), "q2": bubble("זה תופס הכול?", 0),
        "a2": bubble("אין סינון מושלם,<br>וה־AI ממשיך להשתפר.", 1), "plane": PLANE, "chip": flat("AI", 600, 600, 330, "radial-gradient(#17407f,#0a1a38)", "#d8ecff"),
        "lv1": flat("בסיסי", 560, 220, 130, "#0c1c3a", "#fff"), "lv2": flat("רגיל", 560, 220, 130, "#0c1c3a", "#fff"), "lv3": flat("מורחב", 560, 220, 130, "#0c1c3a", "#fff")}

if __name__ == "__main__":
    TEX.mkdir(exist_ok=True)
    with sync_playwright() as p:
        pg = p.chromium.launch().new_page(viewport={"width": 1500, "height": 1920})
        for name, body in (OUT | CAPS).items():
            pg.set_content(f"<style>{CSS}</style><div id=r style='display:inline-block;position:absolute;left:0;top:0'>{body}</div>")
            pg.evaluate("document.fonts.ready")
            pg.locator("#r").screenshot(path=str(TEX / f"{name}.png"), omit_background=True)
    print(json.dumps({f.stem: f.stat().st_size // 1024 for f in sorted(TEX.glob("*.png"))}))
