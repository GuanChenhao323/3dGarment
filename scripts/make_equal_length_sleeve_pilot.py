"""Print original equal-length sleeve coupons and a blinded tape-reading worksheet at 1:1 scale."""

import argparse
from pathlib import Path

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = np.array([[0.0, 0.0], [32.0, 45.0], [99.0, 26.0], [120.0, 0.0]])
WRIST = np.array([35.0, -100.0])
HEM = np.array([[-18.0, -100.0], [88.0, -100.0]])
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)


def bezier(p, t):
    t = np.atleast_1d(t)
    return (
        np.stack(
            ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3), axis=-1
        )
        @ p
    )


def length(p, t=1):
    v = (NODES + 1) * t / 2
    d = (
        3
        * np.stack(((1 - v) ** 2, 2 * v * (1 - v), v * v), axis=1)
        @ np.diff(p, axis=0)
    )
    return t / 2 * np.dot(WEIGHTS, np.linalg.norm(d, axis=1))


def zero(fn, lo, hi):
    flo = fn(lo)
    if flo * fn(hi) > 0:
        raise ValueError("Root not bracketed")
    for _ in range(65):
        mid = (lo + hi) / 2
        if fn(mid) * flo > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def two_cuts():
    def shift(u):
        p = ROOT.copy()
        p[1, 1] += u
        p[2, 1] -= u / 2
        return p

    alt = shift(zero(lambda u: length(shift(u)) - length(ROOT), -90, -35))
    if (
        abs(length(alt) - length(ROOT)) > 1e-8
        or np.linalg.norm(bezier(alt, 2 / 3) - bezier(ROOT, 2 / 3)) > 1e-8
    ):
        raise ValueError("Unequal nominal sewing measurements")
    return ROOT, alt


def readings(c):
    out = []
    for f in (1 / 3, 2 / 3):
        t = zero(lambda u, fraction=f: length(c, u) - fraction * length(c), 0, 1)
        pt = bezier(c, t)[0]
        # Certify the straight tape is within this x-monotone analytical coupon.
        chord = WRIST + np.linspace(0, 1, 501)[:, None] * (pt - WRIST)
        arc = bezier(c, np.linspace(0, 1, 4001))
        top = np.interp(chord[:, 0], arc[:, 0], arc[:, 1])
        if np.max(chord[:, 1] - top) > 1e-4:
            raise ValueError("Tape exits front panel")
        out.append(float(np.linalg.norm(pt - WRIST)))
    return sorted(out)


def allowance(poly, d=8):
    direction = np.roll(poly, -1, axis=0) - poly
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))
    prev = np.roll(normal, 1, axis=0)
    return poly + d * (prev + normal) / (1 + (prev * normal).sum(axis=1))[:, None]


class Pages:
    def __init__(self, output, font, bold):
        pdfmetrics.registerFont(TTFont("pilot", str(font), subfontIndex=0))
        pdfmetrics.registerFont(TTFont("pilotbold", str(bold), subfontIndex=0))
        self.c = Canvas(str(output), pagesize=A4, pageCompression=1)
        self.c.setTitle("同缝长袖山小样 · 实物测量")
        self.page = 0

    def text(self, x, y, s, size=10, bold=False):
        font = "pilotbold" if bold else "pilot"
        self.c.setFont(font, size)
        if x + pdfmetrics.stringWidth(s, font, size) / mm > 203:
            raise ValueError("Text exceeds page: " + s)
        self.c.drawString(x * mm, y * mm, s)

    def line(self, x, y, xx, yy, width=0.55):
        self.c.setLineWidth(width)
        self.c.line(x * mm, y * mm, xx * mm, yy * mm)

    def start(self, title, subtitle):
        self.page += 1
        self.text(16, 278, title, 20, True)
        self.text(16, 266, subtitle, 10)
        self.line(16, 260, 194, 260)
        self.text(170, 9, f"研究小样   {self.page} / 7", 8)

    def end(self):
        self.c.showPage()

    def scale(self):
        self.line(21, 23, 71, 23, 1)
        self.line(13, 27, 13, 77, 1)
        for x in (21, 71):
            self.line(x, 21, x, 25)
        for y in (27, 77):
            self.line(11, y, 15, y)
        self.text(31, 27, "横向 50 mm", 8)
        self.text(16, 53, "纵向 50 mm", 8)

    def path(self, pts, dashed=False):
        self.c.setDash([3, 2] if dashed else [])
        self.c.setLineWidth(0.65 if dashed else 0.95)
        p = self.c.beginPath()
        p.moveTo(*(pts[0] * mm))
        for pt in pts[1:]:
            p.lineTo(*(pt * mm))
        p.close()
        self.c.drawPath(p)
        self.c.setDash([])

    def section(self, y, title, lines):
        self.text(16, y, title, 13, True)
        for j, s in enumerate(lines):
            self.text(16, y - 9 - 6 * j, s, 10)

    def piece(self, p, label):
        self.start(
            label, "A4 原尺寸  ·  实线裁剪，虚线车缝或折边  ·  缝份与折边均已含 8 mm"
        )
        shift = np.array([53.0, 176.0])
        arc = bezier(p, np.linspace(0, 1, 601)) if p is not None else ROOT[[0, 3]]
        loop = np.vstack([arc, HEM[1], HEM[0]])
        self.path(allowance(loop) + shift)
        self.path(loop + shift, True)
        for pt, tag in ((ROOT[0], "L"), (ROOT[-1], "R"), (WRIST, "W")):
            x, y = pt + shift
            self.line(x - 2, y, x + 2, y)
            self.line(x, y - 2, x, y + 2)
            self.text(x - 3, y + 4 if tag == "W" else y - 7, tag, 9, True)
        self.line(104, 108, 104, 143)
        self.line(104, 143, 102, 139)
        self.line(104, 143, 106, 139)
        self.text(108, 124, "经向", 9)
        self.text(60, 230, "上缘接环带。底部虚线为成品袖口。", 10)
        self.text(
            36,
            48,
            (
                "每种前片分别裁两片，纸上代号留在制作记录里。"
                if p is not None
                else "共裁四片。追踪纸样时将印字面朝布料反面，便于与前片同名端对齐。"
            ),
            9,
        )
        self.scale()
        self.end()


def print_packet(a):
    original, alt = two_cuts()
    cap = length(original)
    p = Pages(a.output, a.font, a.bold)
    p.start(
        "同缝长袖山的实物辨认", "一次小样实验  ·  四件独立缝制的短袖筒  ·  单位为毫米"
    )
    p.section(
        245,
        "要测什么",
        [
            "两种前片的袖山缝长相同，曲线在同一参数位置也重合；弯曲形状不同。",
            "把前片缝进同一规格的袖筒，再从袖口到袖山量两条距离，看能否辨认前片。",
        ],
    )
    p.section(
        209,
        "裁剪",
        [
            "用同一块预缩平纹棉布，顺同一经向。以 A4、100% 或「实际大小」打印第 2–5 页。",
            "在每张模板上核对横、纵两个 50 mm 标尺，误差超过 0.5 mm 时重新打印。",
            "分别裁 A、B 前片各两片，公共后片和环带各四片。转印 L、R 和袖口中点 W。",
            "给四件小样分配打乱顺序的独立编号。制作人保存编号与版型的对应表。",
        ],
    )
    p.section(
        165,
        "缝制",
        [
            "令前片与后片正面相对，L 端对 L 端、R 端对 R 端，将两条侧缝从袖山缝至袖口。",
            "翻至正面。袖口沿虚线向内折 8 mm，压线固定，保留前片的 W 标记。",
            "将环带两短边正面相对缝成圈。令短边接缝对齐 L，环带分界标记对齐 R。",
            "环带长边贴合袖筒上缘车缝，前后分别对准相应区段；记录错位、拉伸或返工。",
        ],
    )
    p.section(
        113,
        "测量",
        [
            "测量人领取四件带编号的小样和第 6 页记录表，第 7 页评分钥匙由制作人保管。",
            "轻托袖筒，在前片的上缘缝线上从 L 到 R 量全长。按实测弧长标出 1/3 和 2/3。",
            "用窄软尺从前片 W 到每个标记沿布面取最短路径。软尺贴布，布可随动，保持自然松紧。",
            "读至 1 mm，完全移开软尺并重新放置，再量一次。四件完成后按第 7 页评分。",
        ],
    )
    p.text(16, 62, "本小样独立绘制；布料穿着时的测量误差由实测填写。", 9)
    p.end()
    p.piece(original, "前片 A")
    p.piece(alt, "前片 B")
    p.piece(None, "公共后片")
    # The long strip runs vertically on the sheet so the full sewing line fits A4.
    p.page += 1
    p.text(18, 277, "公共环带", 20, True)
    p.text(18, 263, "各小样裁一条，共四条。", 10)
    for y, lines in [
        (239, ["短边虚线处接合成圈。", "环带 L 点与两片的 L 侧缝对齐。"]),
        (
            196,
            [f"L 至 R 的前片区段 {cap:.2f} mm。", "从 R 回 L 的后片区段为 120.00 mm。"],
        ),
        (145, ["箭头沿经向。标有 L、R 的长边接袖筒，", "另一长边保留原边或锁边。"]),
    ]:
        for i, s in enumerate(lines):
            p.text(18, y - i * 7, s, 10)
    x, y = 145, 20
    total = cap + 120
    rect = np.array([[x, y], [x, y + total], [x + 17, y + total], [x + 17, y]], float)
    p.path(allowance(rect))
    p.path(rect, True)
    for off, s in ((0, "L"), (cap, "R"), (total, "L")):
        p.line(x - 4, y + off, x + 3, y + off)
        p.text(x + 5, y + off + (2 if off == 0 else -4), s, 8, True)
    p.line(152, 88, 152, 133)
    p.line(152, 133, 150, 129)
    p.line(152, 133, 154, 129)
    p.scale()
    p.text(179, 9, "5 / 7", 8)
    p.end()
    p.start("盲测记录表", "测量人填写  ·  每次从布面移开软尺再测  ·  单位为毫米")
    p.section(
        246,
        "样品条件",
        [
            "布料及批次 ____________________     工具与最小刻度 ____________________",
            "印刷标尺实测  横 ______  纵 ______      日期 __________    测量人 __________",
        ],
    )
    p.text(16, 206, "逐次记录", 13, True)
    xs = [16, 44, 65, 100, 137, 192]
    for x, h in zip(xs, ["编号", "轮次", "前袖山全长", "W 到 1/3 点", "W 到 2/3 点"]):
        p.text(x + 1, 193, h, 9, True)
    for j in range(9):
        p.line(16, 188 - 12 * j, 192, 188 - 12 * j)
    for x in xs:
        p.line(x, 188, x, 92)
    for j in range(8):
        p.text(51, 180 - j * 12, str(j % 2 + 1), 10)
    p.section(
        77,
        "制作与测量备注",
        [
            "记录标记错位、缝份误差、皱褶、拉伸、返工和难以贴合软尺的位置。",
            "________________________________________________________________________",
            "________________________________________________________________________",
        ],
    )
    p.end()
    p.start("评分钥匙", "四件盲测记录封存后打开  ·  比较两种裁剪历史")
    pa, pb = np.array(readings(original)), np.array(readings(alt))
    p.section(
        245,
        "纸面参照",
        [
            f"A 的两个理论距离由短到长为 {pa[0]:.2f}、{pa[1]:.2f} mm。",
            f"B 的两个理论距离由短到长为 {pb[0]:.2f}、{pb[1]:.2f} mm。",
            f"两条袖山缝长均为 {cap:.2f} mm。理论距离向量相隔 {np.linalg.norm(pa - pb):.2f} mm。",
        ],
    )
    p.section(
        204,
        "判定",
        [
            "分别对两个标记的两次读数取均值，再将两个均值从小到大排列，记作 s、l。",
            "对 A、B 各计算一次平方误差，即 (s − 理论短值)² + (l − 理论长值)²。",
            "将误差较小者记为推断版型。另对两轮原始读数分别判定；如两轮不同或平局，",
            "记作「不确定」。最后揭开制作记录，逐件报告命中、错误与不确定。",
        ],
    )
    p.section(151, "揭盲记录", [])
    xs = [16, 43, 72, 110, 150, 192]
    for x, h in zip(xs, ["编号", "推断版型", "两轮是否一致", "制作者记录", "判定"]):
        p.text(x + 1, 137, h, 9, True)
    for j in range(5):
        p.line(16, 131 - 12 * j, 192, 131 - 12 * j)
    for x in xs:
        p.line(x, 131, x, 83)
    p.section(
        67,
        "解释",
        [
            "四件是两种原创建模裁片的重复缝制。报告每件与理论读数的偏差、同件重测差异，",
            "并与始终选 A 或始终选 B 的 2/4 命中相比较。整件衣物和其他布种需要独立实测。",
        ],
    )
    p.end()
    p.c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    parser.add_argument(
        "--bold", type=Path, default=Path("C:/Windows/Fonts/msyhbd.ttc")
    )
    print_packet(parser.parse_args())
