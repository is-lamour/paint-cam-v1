"""
Paint Live Draw — живой поток с камеры рисуется в реальном времени внутри
jspaint.app (браузерный клон MS Paint), с панелью управления (Tkinter),
позволяющей на лету менять инструмент, толщину, качество и FPS —
без остановки процесса и без перезапуска браузера/камеры.

Установка зависимостей:
    pip install selenium opencv-python numpy
(нужен установленный Chrome; драйвер Selenium скачивает сам)

Запуск:
    python paint_live_draw.py

Управление:
    - Панель "Настройки" открывается сразу
    - "▶ Старт" — открывает браузер (jspaint.app) и камеру, начинает рисовать
    - Инструмент / Толщина / Качество / FPS можно менять в любой момент —
      изменения подхватываются со следующего кадра
    - "⏸ Стоп" — останавливает поток (браузер и камера не закрываются)
    - "🗑 Очистить" — очищает холст в Paint
    - Закрытие окна — корректно закрывает камеру и браузер
"""

import threading
import time
import colorsys
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

TOOL_PENCIL = "pencil"
TOOL_BRUSH = "brush"
TOOL_SPRAY = "spray"

# Пресеты качества: чем выше номер, тем детальнее и МЕДЛЕННЕЕ.
# scale     - во сколько раз уменьшаем кадр перед обработкой (главный рычаг скорости)
# contours  - макс. число контурных штрихов (карандаш)
# points    - макс. число точек на один контур
# grid      - шаг сетки для кисти/спрея (больше шаг -> меньше мазков -> быстрее)
# density   - точек-разбрызгиваний на узел сетки (спрей)
QUALITY_PRESETS = {
    1: dict(scale=6, contours=50, points=10, cols=14, density=2),
    2: dict(scale=5, contours=70, points=12, cols=18, density=2),
    3: dict(scale=4, contours=90, points=14, cols=22, density=3),
    4: dict(scale=3, contours=120, points=16, cols=26, density=3),
    5: dict(scale=3, contours=150, points=18, cols=30, density=4),
    6: dict(scale=2, contours=180, points=20, cols=34, density=4),
    7: dict(scale=2, contours=220, points=24, cols=38, density=5),
    8: dict(scale=1, contours=260, points=28, cols=44, density=5),
    9: dict(scale=1, contours=310, points=30, cols=50, density=6),
    10: dict(scale=1, contours=380, points=34, cols=58, density=6),
}


# ---------- быстрые генераторы штрихов (оптимизированы под живой поток) ----------

def strokes_pencil_fast(img_rgb, width, max_contours, max_points, color_mode="bw"):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 150)  # без CLAHE - экономим время на живом потоке

    h, w = gray.shape[:2]
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    def is_frame_artifact(c):
        x, y, cw, ch = cv2.boundingRect(c)
        return cw > 0.95 * w and ch > 0.95 * h

    contours = [c for c in contours if cv2.arcLength(c, False) > 6 and not is_frame_artifact(c)]
    contours = sorted(contours, key=lambda c: cv2.arcLength(c, False), reverse=True)[:max_contours]

    # ВАЖНО: сам край (Canny) - это резкий перепад яркости, то есть часто тень.
    # Берём цвет из слегка размытой копии кадра - там цвет уже "усреднён" по
    # соседям и не тянет в чёрный так сильно, как ровно на границе.
    color_ref = cv2.GaussianBlur(img_rgb, (9, 9), 0) if color_mode in ("vivid", "real") else None

    strokes = []
    for cnt in contours:
        peri = cv2.arcLength(cnt, False)
        approx = cv2.approxPolyDP(cnt, 0.015 * peri, False)
        pts = approx.reshape(-1, 2).tolist()

        if color_mode == "vivid":
            samples = [color_ref[min(h - 1, py), min(w - 1, px)] for px, py in pts]
            r, g, b = (np.mean(samples, axis=0) / 255.0)
            hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
            # разноцветный: насыщенность искусственно поднята для яркой,
            # выразительной картинки - цвета НЕ соответствуют реальным 1-в-1
            ss = min(1.0, ss * 1.8 + 0.25)
            vv = 0.45 + 0.35 * vv
            rr, gg, bb = colorsys.hsv_to_rgb(hh, ss, vv)
            color = "#%02x%02x%02x" % (int(rr * 255), int(gg * 255), int(bb * 255))
        elif color_mode == "real":
            samples = [color_ref[min(h - 1, py), min(w - 1, px)] for px, py in pts]
            r, g, b = (np.mean(samples, axis=0) / 255.0)
            hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
            # цветной: настоящие цвета сцены, только не даём уйти в абсолютный
            # чёрный на тёмных участках (иначе линия становится невидимой)
            vv = max(vv, 0.28)
            rr, gg, bb = colorsys.hsv_to_rgb(hh, ss, vv)
            color = "#%02x%02x%02x" % (int(rr * 255), int(gg * 255), int(bb * 255))
        else:
            color = "#1e1e1e"

        if len(pts) > max_points:
            step = max(1, len(pts) // max_points)
            pts = pts[::step]
        if len(pts) >= 2:
            strokes.append({"type": "line", "points": pts, "color": color, "w": max(1, width // 3)})
    return strokes


def strokes_brush_fast(img_rgb, width, cols):
    # дешёвое квантование цвета битовой маской вместо k-means -> на порядок быстрее
    q = ((img_rgb.astype(np.int32) // 32) * 32 + 16).astype(np.uint8)
    h, w = img_rgb.shape[:2]
    grid_step = max(2, w // cols)  # шаг зависит от ЦЕЛЕВОГО числа ячеек, не от абсолютных пикселей -
                                     # иначе на высоком разрешении число мазков взрывается
    # круглые "дабы" внахлёст вместо угловатых линий -> сплошное покрытие,
    # похожее на настоящий мазок кисти, а не на россыпь чёрточек
    radius = max(2, int(grid_step * 0.75) + width // 4)

    strokes = []
    for y in range(0, h, grid_step):
        for x in range(0, w, grid_step):
            color = "#%02x%02x%02x" % tuple(int(c) for c in q[y, x])
            jitter = grid_step // 3
            nx = min(max(x + np.random.randint(-jitter, jitter + 1), 0), w - 1)
            ny = min(max(y + np.random.randint(-jitter, jitter + 1), 0), h - 1)
            strokes.append({"type": "dot", "x": nx, "y": ny, "color": color, "r": radius})
    return strokes


def strokes_spray_fast(img_rgb, width, cols, density):
    h, w = img_rgb.shape[:2]
    grid_step = max(2, w // cols)
    # радиус точки теперь реально растёт с толщиной (раньше был жёстко зашит в 1px)
    dot_radius = max(1, width // 3)
    # разброс завязан на шаг сетки, а не на толщину -> точки не разлетаются
    # слишком далеко от своего цвета и изображение остаётся читаемым
    jitter_std = max(1, grid_step * 0.4)

    strokes = []
    for y in range(0, h, grid_step):
        for x in range(0, w, grid_step):
            color = "#%02x%02x%02x" % tuple(int(c) for c in img_rgb[y, x])
            for _ in range(density):
                dx = int(np.random.normal(0, jitter_std))
                dy = int(np.random.normal(0, jitter_std))
                nx, ny = min(max(x + dx, 0), w - 1), min(max(y + dy, 0), h - 1)
                strokes.append({"type": "dot", "x": nx, "y": ny, "color": color, "r": dot_radius})
    return strokes


def generate_live_strokes(tool, small_rgb, width, preset, pencil_color_mode="bw"):
    if tool == TOOL_PENCIL:
        return strokes_pencil_fast(small_rgb, width, preset["contours"], preset["points"], pencil_color_mode)
    if tool == TOOL_BRUSH:
        return strokes_brush_fast(small_rgb, width, preset["cols"])
    return strokes_spray_fast(small_rgb, width, preset["cols"], preset["density"])


# ---------- JS ----------

DEFINE_LIVE_DRAW_JS = """
window.__liveState = window.__liveState || { lastAuto: null, protectedMask: null, w: 0, h: 0 };

function __ensureLiveState(canvas) {
    const w = canvas.width, h = canvas.height;
    const st = window.__liveState;
    if (!st.protectedMask || st.w !== w || st.h !== h) {
        st.protectedMask = new Uint8Array(w * h);
        st.lastAuto = null;
        st.w = w; st.h = h;
    }
    return st;
}

function __drawStrokesToCtx(ctx, strokes) {
    for (const s of strokes) {
        if (s.type === "line") {
            ctx.strokeStyle = s.color;
            ctx.lineWidth = s.w;
            ctx.lineCap = "round";
            ctx.lineJoin = "round";
            ctx.beginPath();
            ctx.moveTo(s.points[0][0], s.points[0][1]);
            for (let i = 1; i < s.points.length; i++) ctx.lineTo(s.points[i][0], s.points[i][1]);
            ctx.stroke();
        } else if (s.type === "dot") {
            ctx.fillStyle = s.color;
            ctx.beginPath();
            ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
            ctx.fill();
        }
    }
}

// Рисует новый кадр, СОХРАНЯЯ всё, что пользователь нарисовал поверх вручную.
// Логика: если текущий пиксель холста отличается от того, что мы сами
// нарисовали в прошлый раз - значит, поверх что-то нарисовали руками.
// Такой пиксель помечается "защищённым" и больше никогда не перезаписывается
// автопотоком (до нажатия "Очистить").
window.__liveDraw = function(strokes) {
    const canvas = document.querySelector(".main-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const st = __ensureLiveState(canvas);

    const current = ctx.getImageData(0, 0, w, h);

    if (st.lastAuto) {
        const cur = current.data, prev = st.lastAuto.data, mask = st.protectedMask;
        for (let i = 0, p = 0; i < cur.length; i += 4, p++) {
            if (!mask[p]) {
                if (cur[i] !== prev[i] || cur[i + 1] !== prev[i + 1] || cur[i + 2] !== prev[i + 2]) {
                    mask[p] = 1;
                }
            }
        }
    }

    if (!window.__liveTemp) window.__liveTemp = document.createElement("canvas");
    const tmp = window.__liveTemp;
    tmp.width = w; tmp.height = h;
    const tctx = tmp.getContext("2d");
    tctx.fillStyle = "#ffffff";
    tctx.fillRect(0, 0, w, h);
    __drawStrokesToCtx(tctx, strokes);
    const newFrame = tctx.getImageData(0, 0, w, h);

    const finalData = ctx.createImageData(w, h);
    const nd = newFrame.data, cd = current.data, fd = finalData.data, mask = st.protectedMask;
    for (let i = 0, p = 0; i < fd.length; i += 4, p++) {
        if (mask[p]) {
            fd[i] = cd[i]; fd[i + 1] = cd[i + 1]; fd[i + 2] = cd[i + 2]; fd[i + 3] = 255;
        } else {
            fd[i] = nd[i]; fd[i + 1] = nd[i + 1]; fd[i + 2] = nd[i + 2]; fd[i + 3] = 255;
        }
    }
    ctx.putImageData(finalData, 0, 0);
    st.lastAuto = newFrame;
};

window.__clearCanvas = function() {
    const canvas = document.querySelector(".main-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    window.__liveState = { lastAuto: null, protectedMask: null, w: 0, h: 0 };
};
"""

GET_CANVAS_SIZE_JS = """
const canvas = document.querySelector(".main-canvas");
return canvas ? [canvas.width, canvas.height] : null;
"""


# ---------- общее состояние (правится из GUI, читается из фонового потока) ----------

class SharedState:
    def __init__(self):
        self.tool = TOOL_PENCIL
        self.width = 6
        self.quality = 5
        self.fps = 6
        self.pencil_color_mode = "bw"  # "bw" или "color"
        self.clear_requested = False
        self.stop_flag = threading.Event()
        self.running = False


def camera_paint_worker(state: SharedState, status_cb):
    try:
        status_cb("Открываю браузер (jspaint.app)...")
        driver = webdriver.Chrome()
        driver.set_script_timeout(10)
        driver.get("https://jspaint.app")
        WebDriverWait(driver, 20).until(EC.presence_of_element_located((By.CSS_SELECTOR, ".main-canvas")))
        time.sleep(1)
        driver.execute_script(DEFINE_LIVE_DRAW_JS)

        size = driver.execute_script(GET_CANVAS_SIZE_JS)
        if not size:
            status_cb("Ошибка: не найден холст Paint.")
            driver.quit()
            return
        canvas_w, canvas_h = size
        status_cb(f"Холст: {canvas_w}x{canvas_h}. Открываю камеру...")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            status_cb("Ошибка: не удалось открыть камеру.")
            driver.quit()
            return

        status_cb("Рисую с камеры вживую...")
        while not state.stop_flag.is_set():
            if state.clear_requested:
                driver.execute_script("window.__clearCanvas();")
                state.clear_requested = False

            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            preset = QUALITY_PRESETS[state.quality]
            work_w = max(60, canvas_w // preset["scale"])
            work_h = max(45, canvas_h // preset["scale"])
            small = cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_LINEAR)

            strokes = generate_live_strokes(state.tool, small, state.width, preset, state.pencil_color_mode)

            scale = canvas_w / work_w
            for s in strokes:
                if s["type"] == "line":
                    s["points"] = [[int(px * scale), int(py * scale)] for px, py in s["points"]]
                else:
                    s["x"] = int(s["x"] * scale)
                    s["y"] = int(s["y"] * scale)

            driver.execute_script("window.__liveDraw(arguments[0]);", strokes)

            elapsed = time.time() - t0
            target_dt = 1.0 / max(1, state.fps)
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
            actual_fps = 1.0 / max(1e-6, time.time() - t0)
            status_cb(f"FPS: {actual_fps:.1f} | штрихов: {len(strokes)} | инструмент: {state.tool}")

        cap.release()
        driver.quit()
        status_cb("Остановлено.")
    except Exception as e:
        status_cb(f"Ошибка: {e}")


# ---------- GUI панель управления ----------

class ControlPanel:
    def __init__(self, root):
        self.root = root
        self.root.title("Paint Live Draw — панель управления")
        self.state = SharedState()
        self.worker_thread = None

        frm = tk.Frame(root, padx=10, pady=10)
        frm.pack()

        tk.Label(frm, text="Инструмент:").grid(row=0, column=0, sticky="w")
        self.tool_var = tk.StringVar(value=TOOL_PENCIL)
        for i, (val, label) in enumerate([(TOOL_PENCIL, "Карандаш"), (TOOL_BRUSH, "Кисть"), (TOOL_SPRAY, "Спрей")]):
            tk.Radiobutton(frm, text=label, variable=self.tool_var, value=val,
                           command=self.on_change).grid(row=0, column=1 + i, sticky="w")

        tk.Label(frm, text="Карандаш:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.pencil_color_var = tk.StringVar(value="bw")
        tk.Radiobutton(frm, text="Ч/Б", variable=self.pencil_color_var, value="bw",
                       command=self.on_change).grid(row=1, column=1, sticky="w", pady=(4, 0))
        tk.Radiobutton(frm, text="Разноцветный", variable=self.pencil_color_var, value="vivid",
                       command=self.on_change).grid(row=1, column=2, sticky="w", pady=(4, 0))
        tk.Radiobutton(frm, text="Цветной (реальные цвета)", variable=self.pencil_color_var, value="real",
                       command=self.on_change).grid(row=1, column=3, sticky="w", pady=(4, 0))

        tk.Label(frm, text="Толщина:").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.width_scale = tk.Scale(frm, from_=1, to=30, orient=tk.HORIZONTAL, length=220,
                                     command=lambda v: self.on_change())
        self.width_scale.set(6)
        self.width_scale.grid(row=2, column=1, columnspan=3, sticky="w", pady=(8, 0))

        tk.Label(frm, text="Качество (1 быстро — 10 детально):").grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.quality_scale = tk.Scale(frm, from_=1, to=10, orient=tk.HORIZONTAL, length=220,
                                       command=lambda v: self.on_change())
        self.quality_scale.set(5)
        self.quality_scale.grid(row=3, column=1, columnspan=3, sticky="w", pady=(8, 0))

        tk.Label(frm, text="Целевой FPS:").grid(row=4, column=0, sticky="w", pady=(8, 0))
        self.fps_scale = tk.Scale(frm, from_=1, to=30, orient=tk.HORIZONTAL, length=220,
                                   command=lambda v: self.on_change())
        self.fps_scale.set(6)
        self.fps_scale.grid(row=4, column=1, columnspan=3, sticky="w", pady=(8, 0))

        btns = tk.Frame(frm)
        btns.grid(row=5, column=0, columnspan=4, pady=(12, 0))
        self.start_btn = tk.Button(btns, text="▶ Старт", command=self.on_start, width=12)
        self.start_btn.pack(side=tk.LEFT, padx=4)
        self.stop_btn = tk.Button(btns, text="⏸ Стоп", command=self.on_stop, width=12, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4)
        self.clear_btn = tk.Button(btns, text="🗑 Очистить", command=self.on_clear, width=12)
        self.clear_btn.pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="Готов. Нажмите «Старт».")
        tk.Label(root, textvariable=self.status_var, anchor="w", bg="#e8e8e8", padx=8, pady=6)\
            .pack(fill=tk.X, side=tk.BOTTOM)

        root.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_change(self):
        # применяется со следующего кадра фоновым потоком - никакого перезапуска не нужно
        self.state.tool = self.tool_var.get()
        self.state.pencil_color_mode = self.pencil_color_var.get()
        self.state.width = self.width_scale.get()
        self.state.quality = self.quality_scale.get()
        self.state.fps = self.fps_scale.get()

    def set_status(self, text):
        self.root.after(0, lambda: self.status_var.set(text))

    def on_start(self):
        if self.worker_thread and self.worker_thread.is_alive():
            return
        self.on_change()
        self.state.stop_flag.clear()
        self.worker_thread = threading.Thread(
            target=camera_paint_worker, args=(self.state, self.set_status), daemon=True
        )
        self.worker_thread.start()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)

    def on_stop(self):
        self.state.stop_flag.set()
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)

    def on_clear(self):
        self.state.clear_requested = True

    def on_close(self):
        self.state.stop_flag.set()
        time.sleep(0.3)
        self.root.destroy()


def main():
    root = tk.Tk()
    ControlPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()