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

import os
import threading
import time
import colorsys
import tkinter as tk
from tkinter import ttk, filedialog

import cv2
import numpy as np
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

TOOL_PENCIL = "pencil"
TOOL_BRUSH = "brush"
TOOL_SPRAY = "spray"

SOURCE_CAMERA = "camera"
SOURCE_PHOTO = "photo"
SOURCE_VIDEO = "video"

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


# ---------- рендер тех же штрихов в OpenCV (для экспорта в файл) ----------
# Зеркалит __drawStrokesToCtx из JS, чтобы сохранённый PNG/MP4 совпадал
# с тем, что видно вживую в jsPaint.

def _hex_to_bgr(hex_color):
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return (b, g, r)


def draw_strokes_cv(canvas_bgr, strokes):
    for s in strokes:
        color = _hex_to_bgr(s["color"])
        if s["type"] == "line":
            pts = np.array(s["points"], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(canvas_bgr, [pts], False, color, max(1, int(s["w"])), cv2.LINE_AA)
        else:
            cv2.circle(canvas_bgr, (int(s["x"]), int(s["y"])), max(1, int(s["r"])), color, -1, cv2.LINE_AA)


def make_output_path(src_path, ext):
    base, _ = os.path.splitext(src_path)
    candidate = f"{base}_paint{ext}"
    if not os.path.exists(candidate):
        return candidate
    return f"{base}_paint_{time.strftime('%Y%m%d_%H%M%S')}{ext}"


def process_frame_to_canvas(frame_bgr, tool, width, quality, pencil_color_mode, out_w, out_h):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    preset = QUALITY_PRESETS[quality]
    work_w = max(60, out_w // preset["scale"])
    work_h = max(45, out_h // preset["scale"])
    small = cv2.resize(frame_rgb, (work_w, work_h), interpolation=cv2.INTER_LINEAR)

    strokes = generate_live_strokes(tool, small, width, preset, pencil_color_mode)

    scale = out_w / work_w
    for s in strokes:
        if s["type"] == "line":
            s["points"] = [[int(px * scale), int(py * scale)] for px, py in s["points"]]
        else:
            s["x"] = int(s["x"] * scale)
            s["y"] = int(s["y"] * scale)

    canvas = np.full((out_h, out_w, 3), 255, np.uint8)
    draw_strokes_cv(canvas, strokes)
    return canvas, len(strokes)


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
        self.source = SOURCE_CAMERA
        self.source_path = None
        self.output_path = None  # если задано ("Сохранить как...") - пишем сюда, иначе автопуть
        self.clear_requested = False
        self.stop_flag = threading.Event()
        self.running = False


# ---------- камера: как раньше, живой поток рисуется прямо в jsPaint ----------

def camera_paint_worker(state: SharedState, status_cb, done_cb=None):
    driver = None
    cap = None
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
            return
        canvas_w, canvas_h = size
        status_cb(f"Холст: {canvas_w}x{canvas_h}. Открываю камеру...")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            status_cb("Ошибка: не удалось открыть камеру.")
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
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            preset = QUALITY_PRESETS[state.quality]
            work_w = max(60, canvas_w // preset["scale"])
            work_h = max(45, canvas_h // preset["scale"])
            small = cv2.resize(frame_rgb, (work_w, work_h), interpolation=cv2.INTER_LINEAR)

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

        status_cb("Остановлено.")
    except Exception as e:
        status_cb(f"Ошибка: {e}")
    finally:
        if cap is not None:
            cap.release()
        if driver is not None:
            driver.quit()
        if done_cb:
            done_cb()


# ---------- фото/видео: без браузера, результат сразу пишется в файл ----------

def export_photo_worker(state: SharedState, status_cb, preview_cb=None, result_cb=None, done_cb=None):
    try:
        path = state.source_path
        img = cv2.imread(path)
        if img is None:
            status_cb(f"Ошибка: не удалось открыть фото: {path}")
            return
        h, w = img.shape[:2]
        out_path = state.output_path or make_output_path(path, ".png")
        if result_cb:
            result_cb(out_path)

        status_cb(f"Обрабатываю фото... -> {out_path}")
        last_save = 0.0
        canvas = None
        while not state.stop_flag.is_set():
            t0 = time.time()
            canvas, n = process_frame_to_canvas(img, state.tool, state.width, state.quality,
                                                 state.pencil_color_mode, w, h)
            if preview_cb:
                preview_cb(canvas)

            now = time.time()
            if now - last_save > 1.0:  # не долбим диск на каждый кадр статичного фото
                cv2.imwrite(out_path, canvas)
                last_save = now
                status_cb(f"Штрихов: {n} | сохраняю в: {out_path}")

            elapsed = time.time() - t0
            target_dt = 1.0 / max(1, state.fps)
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)

        if canvas is not None:
            cv2.imwrite(out_path, canvas)
        status_cb(f"Готово! Фото сохранено: {out_path}")
    except Exception as e:
        status_cb(f"Ошибка: {e}")
    finally:
        if done_cb:
            done_cb()


def export_video_worker(state: SharedState, status_cb, preview_cb=None, result_cb=None, done_cb=None):
    cap = None
    writer = None
    try:
        path = state.source_path
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            status_cb(f"Ошибка: не удалось открыть видео: {path}")
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_fps = max(1, state.fps)
        out_path = state.output_path or make_output_path(path, ".mp4")
        if result_cb:
            result_cb(out_path)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))

        # целевой FPS ниже исходного -> пропускаем кадры, чтобы обработка не
        # занимала вечность и длительность ролика осталась примерно верной
        skip = max(1, round(src_fps / out_fps))

        status_cb("Обрабатываю видео...")
        idx_in = 0
        idx_out = 0
        while not state.stop_flag.is_set():
            ok, frame = cap.read()
            if not ok:
                break  # конец файла
            if idx_in % skip != 0:
                idx_in += 1
                continue

            canvas, n = process_frame_to_canvas(frame, state.tool, state.width, state.quality,
                                                 state.pencil_color_mode, w, h)
            writer.write(canvas)
            if preview_cb and idx_out % 2 == 0:
                preview_cb(canvas)

            idx_in += 1
            idx_out += 1
            progress = f"{idx_in}/{total}" if total else str(idx_in)
            status_cb(f"Кадр {progress} | записано {idx_out} | штрихов: {n} | -> {out_path}")

        status_cb(f"Готово! Видео сохранено: {out_path} ({idx_out} кадров)")
    except Exception as e:
        status_cb(f"Ошибка: {e}")
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if done_cb:
            done_cb()


# ---------- GUI панель управления ----------

class ControlPanel:
    def __init__(self, root):
        self.root = root
        self.root.title("Paint Live Draw — панель управления")
        self.state = SharedState()
        self.worker_thread = None

        frm = tk.Frame(root, padx=10, pady=10)
        frm.pack()

        tk.Label(frm, text="Источник:").grid(row=0, column=0, sticky="w")
        self.source_var = tk.StringVar(value=SOURCE_CAMERA)
        for i, (val, label) in enumerate([(SOURCE_CAMERA, "Камера"), (SOURCE_PHOTO, "Фото"), (SOURCE_VIDEO, "Видео")]):
            tk.Radiobutton(frm, text=label, variable=self.source_var, value=val,
                           command=self.on_source_change).grid(row=0, column=1 + i, sticky="w")

        self.browse_btn = tk.Button(frm, text="Обзор...", command=self.on_browse, width=10, state=tk.DISABLED)
        self.browse_btn.grid(row=0, column=4, sticky="w", padx=(8, 0))

        self.file_label_var = tk.StringVar(value="")
        tk.Label(frm, textvariable=self.file_label_var, fg="#555", anchor="w")\
            .grid(row=1, column=0, columnspan=4, sticky="w")

        self.save_as_btn = tk.Button(frm, text="Сохранить как...", command=self.on_save_as,
                                      width=15, state=tk.DISABLED)
        self.save_as_btn.grid(row=1, column=4, sticky="w", padx=(8, 0))

        self.output_path_var = tk.StringVar(value="")
        tk.Label(frm, textvariable=self.output_path_var, fg="#1a7f37", anchor="w", wraplength=760, justify="left")\
            .grid(row=2, column=0, columnspan=5, sticky="w")

        self.preview_w, self.preview_h = 640, 360
        self.preview_canvas = tk.Canvas(frm, width=self.preview_w, height=self.preview_h,
                                         bg="#dddddd", highlightthickness=1, highlightbackground="#aaaaaa")
        self.preview_canvas.grid(row=3, column=0, columnspan=5, pady=(6, 6))
        self.preview_placeholder = self.preview_canvas.create_text(
            self.preview_w // 2, self.preview_h // 2,
            text="Превью появится после «Старт» (для фото/видео)", fill="#777"
        )
        self.preview_photo = None  # держим ссылку на tk.PhotoImage, иначе Tk соберёт мусор

        tk.Label(frm, text="Инструмент:").grid(row=4, column=0, sticky="w", pady=(8, 0))
        self.tool_var = tk.StringVar(value=TOOL_PENCIL)
        for i, (val, label) in enumerate([(TOOL_PENCIL, "Карандаш"), (TOOL_BRUSH, "Кисть"), (TOOL_SPRAY, "Спрей")]):
            tk.Radiobutton(frm, text=label, variable=self.tool_var, value=val,
                           command=self.on_change).grid(row=4, column=1 + i, sticky="w", pady=(8, 0))

        tk.Label(frm, text="Карандаш:").grid(row=5, column=0, sticky="w", pady=(4, 0))
        self.pencil_color_var = tk.StringVar(value="bw")
        tk.Radiobutton(frm, text="Ч/Б", variable=self.pencil_color_var, value="bw",
                       command=self.on_change).grid(row=5, column=1, sticky="w", pady=(4, 0))
        tk.Radiobutton(frm, text="Разноцветный", variable=self.pencil_color_var, value="vivid",
                       command=self.on_change).grid(row=5, column=2, sticky="w", pady=(4, 0))
        tk.Radiobutton(frm, text="Цветной (реальные цвета)", variable=self.pencil_color_var, value="real",
                       command=self.on_change).grid(row=5, column=3, sticky="w", pady=(4, 0))

        tk.Label(frm, text="Толщина:").grid(row=6, column=0, sticky="w", pady=(8, 0))
        self.width_scale = tk.Scale(frm, from_=1, to=30, orient=tk.HORIZONTAL, length=220,
                                     command=lambda v: self.on_change())
        self.width_scale.set(6)
        self.width_scale.grid(row=6, column=1, columnspan=3, sticky="w", pady=(8, 0))

        tk.Label(frm, text="Качество (1 быстро — 10 детально):").grid(row=7, column=0, sticky="w", pady=(8, 0))
        self.quality_scale = tk.Scale(frm, from_=1, to=10, orient=tk.HORIZONTAL, length=220,
                                       command=lambda v: self.on_change())
        self.quality_scale.set(5)
        self.quality_scale.grid(row=7, column=1, columnspan=3, sticky="w", pady=(8, 0))

        tk.Label(frm, text="Целевой FPS:").grid(row=8, column=0, sticky="w", pady=(8, 0))
        self.fps_scale = tk.Scale(frm, from_=1, to=30, orient=tk.HORIZONTAL, length=220,
                                   command=lambda v: self.on_change())
        self.fps_scale.set(6)
        self.fps_scale.grid(row=8, column=1, columnspan=3, sticky="w", pady=(8, 0))

        btns = tk.Frame(frm)
        btns.grid(row=9, column=0, columnspan=5, pady=(12, 0))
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
        self.state.source = self.source_var.get()

    def on_source_change(self):
        source = self.source_var.get()
        self.browse_btn.config(state=tk.NORMAL if source != SOURCE_CAMERA else tk.DISABLED)
        self.save_as_btn.config(state=tk.NORMAL if source != SOURCE_CAMERA else tk.DISABLED)
        if source == SOURCE_CAMERA:
            self.state.source_path = None
            self.file_label_var.set("")
        self.state.output_path = None
        self.output_path_var.set("")
        self.on_change()

    def on_browse(self):
        source = self.source_var.get()
        if source == SOURCE_PHOTO:
            path = filedialog.askopenfilename(
                title="Выберите фото",
                filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Все файлы", "*.*")],
            )
        else:
            path = filedialog.askopenfilename(
                title="Выберите видео",
                filetypes=[("Видео", "*.mp4 *.avi *.mov *.mkv *.webm"), ("Все файлы", "*.*")],
            )
        if path:
            self.state.source_path = path
            self.file_label_var.set(os.path.basename(path))
            # новый исходник - старый выбранный путь сохранения больше не подходит
            self.state.output_path = None
            self.output_path_var.set("")

    def on_save_as(self):
        source = self.source_var.get()
        if source == SOURCE_PHOTO:
            default = make_output_path(self.state.source_path, ".png") if self.state.source_path else "result.png"
            path = filedialog.asksaveasfilename(
                title="Сохранить фото как...",
                defaultextension=".png",
                initialfile=os.path.basename(default),
                filetypes=[("PNG", "*.png"), ("Все файлы", "*.*")],
            )
        else:
            default = make_output_path(self.state.source_path, ".mp4") if self.state.source_path else "result.mp4"
            path = filedialog.asksaveasfilename(
                title="Сохранить видео как...",
                defaultextension=".mp4",
                initialfile=os.path.basename(default),
                filetypes=[("MP4", "*.mp4"), ("Все файлы", "*.*")],
            )
        if path:
            self.state.output_path = path
            self.output_path_var.set(f"Сохранится в: {path}")

    def set_status(self, text):
        self.root.after(0, lambda: self.status_var.set(text))

    def set_result(self, path):
        self.root.after(0, lambda: self.output_path_var.set(f"Сохраняется в: {path}"))

    def set_preview(self, canvas_bgr):
        # с фонового потока - только планируем обновление в главном
        self.root.after(0, lambda: self._update_preview(canvas_bgr))

    def _update_preview(self, canvas_bgr):
        h, w = canvas_bgr.shape[:2]
        # вписываем в фиксированный холст без обрезки и без "усыхания" виджета
        scale = min(self.preview_w / w, self.preview_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(canvas_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", resized)
        if not ok:
            return
        img = tk.PhotoImage(data=buf.tobytes())
        self.preview_canvas.delete("all")
        x = (self.preview_w - new_w) // 2
        y = (self.preview_h - new_h) // 2
        self.preview_canvas.create_image(x, y, anchor="nw", image=img)
        self.preview_photo = img  # держим ссылку, иначе Tk соберёт мусор

    def on_start(self):
        if self.worker_thread and self.worker_thread.is_alive():
            return
        self.on_change()
        if self.state.source in (SOURCE_PHOTO, SOURCE_VIDEO) and not self.state.source_path:
            self.status_var.set("Сначала выберите файл (кнопка «Обзор...»).")
            return
        self.state.stop_flag.clear()
        if self.state.source == SOURCE_CAMERA:
            worker = camera_paint_worker
            args = (self.state, self.set_status, self.on_worker_done)
        elif self.state.source == SOURCE_PHOTO:
            worker = export_photo_worker
            args = (self.state, self.set_status, self.set_preview, self.set_result, self.on_worker_done)
        else:
            worker = export_video_worker
            args = (self.state, self.set_status, self.set_preview, self.set_result, self.on_worker_done)
        self.worker_thread = threading.Thread(target=worker, args=args, daemon=True)
        self.worker_thread.start()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)

    def on_worker_done(self):
        # видео может завершиться само (конец файла) без нажатия "Стоп" -
        # кнопки нужно вернуть в исходное состояние из любого потока
        self.root.after(0, self._reset_buttons)

    def _reset_buttons(self):
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)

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