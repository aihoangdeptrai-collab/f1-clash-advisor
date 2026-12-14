"""Interactive tkinter ROI calibration tool for matching your iPhone HUD layout."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

from .capture import FileCaptureSource, WindowCaptureSource
from .vision import ROIConfig


def run_calibrator(
    rois_path: Path,
    window_query: str | None = None,
    source_path: str | None = None,
) -> int:
    roi_cfg = ROIConfig.from_file(rois_path)

    if source_path:
        src = FileCaptureSource(source_path)
        frame = src.grab()
        src.close()
    elif window_query:
        src = WindowCaptureSource(window_query)
        frame = src.grab()
        src.close()
    else:
        raise ValueError("Provide either --window or --source to calibrate ROIs.")

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_h, img_w = rgb.shape[:2]
    max_w, max_h = 1100, 680
    scale = min(1.0, max_w / img_w, max_h / img_h)
    disp_w, disp_h = int(img_w * scale), int(img_h * scale)

    resized = cv2.resize(rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    pil_img = Image.fromarray(resized)

    root = tk.Tk()
    root.title(f"ROI Calibrator - {rois_path.name}")
    root.configure(bg="#11161f")

    keys = list(roi_cfg.rois.keys())
    selected_key = tk.StringVar(value=keys[0])
    status_var = tk.StringVar(
        value="Select an ROI on the left, then click-drag on the image to redefine it."
    )

    main_frame = tk.Frame(root, bg="#11161f")
    main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    sidebar = tk.Frame(main_frame, bg="#18202c", width=210, padx=8, pady=8)
    sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

    tk.Label(
        sidebar, text="HUD Regions", fg="#f5f7fa", bg="#18202c", font=("SF Pro Display", 13, "bold")
    ).pack(anchor="w", pady=(0, 6))

    listbox = tk.Listbox(
        sidebar,
        bg="#11161f",
        fg="#e1e8f0",
        selectbackground="#2980b9",
        font=("Menlo", 11),
        height=len(keys),
        exportselection=False,
    )
    for k in keys:
        listbox.insert(tk.END, k)
    listbox.selection_set(0)
    listbox.pack(fill=tk.BOTH, expand=True)

    def _on_select(_event=None) -> None:
        sel = listbox.curselection()
        if sel:
            selected_key.set(keys[sel[0]])
            _redraw()

    listbox.bind("<<ListboxSelect>>", _on_select)

    def _save() -> None:
        roi_cfg.save(rois_path)
        status_var.set(f"Saved updated ROIs to {rois_path}")

    tk.Button(
        sidebar,
        text="Save rois.json",
        command=_save,
        bg="#2ecc71",
        fg="#11161f",
        font=("SF Pro Text", 12, "bold"),
        pady=6,
    ).pack(fill=tk.X, pady=(10, 0))

    canvas_frame = tk.Frame(main_frame, bg="#11161f")
    canvas_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    canvas = tk.Canvas(canvas_frame, width=disp_w, height=disp_h, highlightthickness=0)
    canvas.pack()
    tk_photo = ImageTk.PhotoImage(pil_img)
    canvas.create_image(0, 0, anchor=tk.NW, image=tk_photo)

    tk.Label(
        canvas_frame,
        textvariable=status_var,
        fg="#b8c4d4",
        bg="#11161f",
        font=("SF Pro Text", 11),
    ).pack(anchor="w", pady=(6, 0))

    drag_state: dict[str, int | None] = {"x0": None, "y0": None, "rect": None}

    def _redraw() -> None:
        canvas.delete("roi")
        active = selected_key.get()
        for key, (nx, ny, nw, nh) in roi_cfg.rois.items():
            x1, y1 = nx * disp_w, ny * disp_h
            x2, y2 = (nx + nw) * disp_w, (ny + nh) * disp_h
            color = "#f1c40f" if key == active else "#3498db"
            width = 3 if key == active else 1
            canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=width, tags="roi")
            canvas.create_text(
                x1 + 3,
                max(8, y1 - 8),
                text=key,
                anchor=tk.NW,
                fill=color,
                font=("Menlo", 10, "bold"),
                tags="roi",
            )

    def _on_press(event) -> None:
        drag_state["x0"] = max(0, min(disp_w, event.x))
        drag_state["y0"] = max(0, min(disp_h, event.y))
        if drag_state["rect"] is not None:
            canvas.delete(drag_state["rect"])
        drag_state["rect"] = canvas.create_rectangle(
            drag_state["x0"], drag_state["y0"], drag_state["x0"], drag_state["y0"],
            outline="#ff4d4d", width=2,
        )

    def _on_drag(event) -> None:
        if drag_state["rect"] is None or drag_state["x0"] is None or drag_state["y0"] is None:
            return
        x1 = max(0, min(disp_w, event.x))
        y1 = max(0, min(disp_h, event.y))
        canvas.coords(drag_state["rect"], drag_state["x0"], drag_state["y0"], x1, y1)

    def _on_release(event) -> None:
        if drag_state["x0"] is None or drag_state["y0"] is None:
            return
        x0, y0 = drag_state["x0"], drag_state["y0"]
        x1 = max(0, min(disp_w, event.x))
        y1 = max(0, min(disp_h, event.y))
        if drag_state["rect"] is not None:
            canvas.delete(drag_state["rect"])
            drag_state["rect"] = None

        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        if right - left < 6 or bottom - top < 6:
            return

        key = selected_key.get()
        roi_cfg.rois[key] = [
            round(left / disp_w, 4),
            round(top / disp_h, 4),
            round((right - left) / disp_w, 4),
            round((bottom - top) / disp_h, 4),
        ]
        status_var.set(f"Updated {key}: {roi_cfg.rois[key]} (click Save to persist)")
        _redraw()

    canvas.bind("<ButtonPress-1>", _on_press)
    canvas.bind("<B1-Motion>", _on_drag)
    canvas.bind("<ButtonRelease-1>", _on_release)

    _redraw()
    root.mainloop()
    return 0
