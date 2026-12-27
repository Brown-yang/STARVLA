import csv
from html import escape
from pathlib import Path

D = Path(__file__).resolve().parent
rows = list(csv.DictReader((D / "video_selection.csv").open()))
page = [
    """<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>STARVLA 配对录像</title>
<style>body{font:16px/1.55 system-ui,sans-serif;background:#f6f8fa;color:#192d43;max-width:1140px;margin:auto;padding:2vw}section{background:white;padding:1em 1.4em;margin:1.4em 0;border:1px solid #d9e2ed;border-radius:10px}h2{margin:0;font-size:1.15em}small{color:#526278}article{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1em}video{width:100%;background:#17293a;border-radius:5px}b{color:#006e75}em{color:#ad431f;font-style:normal}a{color:#12677a}button{background:#16445a;color:white;border:0;border-radius:6px;padding:.6em;margin:.5em 1em .8em 0;cursor:pointer}@media(max-width:600px){article{grid-template-columns:1fr}}</style>
<h1>STARVLA 配对录像</h1><p>每个套件按三种方法的成败组合分组，取任务名及初态编号排序后的首例。共 33 组，仅用于查看案例。成功率按全量测试计算。视频路径相对于此网页，需保留原目录结构。</p>"""
]
for r in rows:
    page.append(
        f"<section><small>{escape(r['suite'])} · Reset {r['reset']} · {r['fingerprint'][:12]}</small><h2>{escape(r['task'])}</h2>"
    )
    page.append(
        """<button onclick="this.parentNode.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play()})">从头播放本组</button><button onclick="this.parentNode.querySelectorAll('video').forEach(v=>v.pause())">暂停本组</button><article>"""
    )
    for key, title in [("fixed_h8", "Fixed-H=8"), ("endpoint", "Semantic Endpoint"), ("full", "Full")]:
        link = escape(r[key + "_video"], quote=True)
        mark = "<b>成功</b>" if r[key] == "1" else "<em>失败</em>"
        page.append(
            f'<div><a href="{link}">{title}</a> · {mark}<video preload="none" muted playsinline controls src="{link}"></video></div>'
        )
    page.append("</article></section>")
(D / "videos.html").write_text("".join(page) + "</html>")
