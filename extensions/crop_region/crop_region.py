"""
Crop Region extension for VisoMaster
====================================

Lets the user draw a custom rectangle on a frame of the loaded video (or on the
loaded picture). From then on ONLY that region is fed to the app: preview,
face detection, swapping, playback, recording, batch jobs - everything works on
the cropped frames, and the saved output has the cropped size.

How to use
----------
1. Drop this file in the ``extensions/`` folder and restart VisoMaster.
2. Open the "Crop" tab (top tab row).
3. Click "Draw crop on current frame...", drag a rectangle (drag inside to
   move it, drag the handles to resize it, or type X / Y / W / H), optionally
   scrub to another frame with the slider, then press "Apply".
4. "Reset crop" goes back to the full frame. The checkbox enables/disables it
   without losing the rectangle.

Crops are remembered per media file (or one shared crop for every file) in
``extensions/_crop_region.json``.

How it works
------------
The extension hook API only sees frames AFTER processing and cannot change
their size, so a real crop has to happen where frames are read. This extension
wraps ``misc_helpers.read_frame`` / ``read_image_file`` and the FFmpeg input
stream reader of the VideoProcessor. The crop is stored as fractions of the
(rotated) full frame, so it is resolution independent. Thumbnails and the
timeline previews keep showing the full frame on purpose.
"""

import json
import os
import sys
import traceback

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

import app.helpers.miscellaneous as misc_helpers

CONFIG_NAME = "_crop_region.json"
MIN_CROP_PX = 16

# Files whose calls to read_image_file() must see the cropped picture
# (i.e. the media being processed, not source-face images or thumbnails).
_IMAGE_CROP_CALLERS = {
    "video_processor.py",
    "card_actions.py",
    "video_control_actions.py",
}
# Files that open their OWN capture of the target video but must still see the
# cropped frames (the issue scanner has to detect faces exactly like playback).
_CAPTURE_CROP_CALLERS = {"issue_scanner.py"}


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def _norm_path(path):
    try:
        return os.path.normcase(os.path.abspath(str(path)))
    except Exception:
        return str(path)


def _caller_file(depth=2):
    try:
        return os.path.basename(sys._getframe(depth).f_code.co_filename)
    except Exception:
        return ""


def crop_frame(frame, rect):
    """Crop ``frame`` (H, W, 3) with ``rect`` = (x0, y0, x1, y1) as fractions.

    The result always has an even width/height (video encoders require it).
    """
    h, w = frame.shape[:2]
    x0 = int(round(rect[0] * w))
    y0 = int(round(rect[1] * h))
    x1 = int(round(rect[2] * w))
    y1 = int(round(rect[3] * h))

    cw = max(min(x1 - x0, w), min(MIN_CROP_PX, w))
    ch = max(min(y1 - y0, h), min(MIN_CROP_PX, h))
    cw -= cw % 2
    ch -= ch % 2
    cw = max(cw, 2)
    ch = max(ch, 2)

    x0 = min(max(x0, 0), max(w - cw, 0))
    y0 = min(max(y0, 0), max(h - ch, 0))
    return np.ascontiguousarray(frame[y0 : y0 + ch, x0 : x0 + cw])


def resize_to_height(frame, target_height):
    """Same behaviour as the 'preview_target_height' step of read_frame()."""
    if target_height is None:
        return frame
    h, w = frame.shape[:2]
    if h == 0 or target_height == h:
        return frame
    tw = int(target_height * (w / h))
    if tw % 2 != 0:
        tw += 1
    inter = cv2.INTER_LANCZOS4 if target_height > h else cv2.INTER_AREA
    return cv2.resize(frame, (tw, int(target_height)), interpolation=inter)


def _valid_rect(r):
    try:
        x0, y0, x1, y1 = [float(v) for v in r]
    except Exception:
        return None
    x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
    y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
    if x1 - x0 < 0.001 or y1 - y0 < 0.001:
        return None
    if x0 <= 0.0005 and y0 <= 0.0005 and x1 >= 0.9995 and y1 >= 0.9995:
        return None  # whole frame == no crop
    return (x0, y0, x1, y1)


# --------------------------------------------------------------------------- #
# Interactive canvas
# --------------------------------------------------------------------------- #
class _CropCanvas(QtWidgets.QWidget):
    """Shows an image and lets the user draw / move / resize a rectangle."""

    rectChanged = QtCore.Signal()

    HANDLE = 9  # px, half-size of the grab zone

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(480, 320)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self._img = None  # QImage
        self._l = self._t = self._r = self._b = None  # rect in image pixels
        self._mode = None  # "new" | "move" | handle name
        self._anchor = None
        self._move_off = None

    # -- image / rect access ------------------------------------------------
    def set_image(self, qimg):
        self._img = qimg
        self.update()

    def image_size(self):
        if self._img is None:
            return 0, 0
        return self._img.width(), self._img.height()

    def rect_px(self):
        """(x, y, w, h) in image pixels or None."""
        if self._l is None:
            return None
        l, r = sorted((self._l, self._r))
        t, b = sorted((self._t, self._b))
        return int(round(l)), int(round(t)), int(round(r - l)), int(round(b - t))

    def set_rect_px(self, x, y, w, h, emit=False):
        iw, ih = self.image_size()
        if iw == 0:
            return
        l = min(max(x, 0), iw)
        t = min(max(y, 0), ih)
        r = min(max(x + w, 0), iw)
        b = min(max(y + h, 0), ih)
        self._l, self._t, self._r, self._b = l, t, r, b
        self.update()
        if emit:
            self.rectChanged.emit()

    def clear_rect(self):
        self._l = self._t = self._r = self._b = None
        self.update()
        self.rectChanged.emit()

    # -- geometry -----------------------------------------------------------
    def _view(self):
        iw, ih = self.image_size()
        if iw == 0:
            return 1.0, 0.0, 0.0
        s = min(self.width() / iw, self.height() / ih)
        ox = (self.width() - iw * s) / 2.0
        oy = (self.height() - ih * s) / 2.0
        return s, ox, oy

    def _to_img(self, p):
        s, ox, oy = self._view()
        iw, ih = self.image_size()
        x = min(max((p.x() - ox) / s, 0), iw)
        y = min(max((p.y() - oy) / s, 0), ih)
        return x, y

    def _rect_widget(self):
        if self._l is None:
            return None
        s, ox, oy = self._view()
        l, r = sorted((self._l, self._r))
        t, b = sorted((self._t, self._b))
        return QtCore.QRectF(ox + l * s, oy + t * s, (r - l) * s, (b - t) * s)

    def _handles(self, rw):
        cx, cy = rw.center().x(), rw.center().y()
        return {
            "tl": QtCore.QPointF(rw.left(), rw.top()),
            "t": QtCore.QPointF(cx, rw.top()),
            "tr": QtCore.QPointF(rw.right(), rw.top()),
            "r": QtCore.QPointF(rw.right(), cy),
            "br": QtCore.QPointF(rw.right(), rw.bottom()),
            "b": QtCore.QPointF(cx, rw.bottom()),
            "bl": QtCore.QPointF(rw.left(), rw.bottom()),
            "l": QtCore.QPointF(rw.left(), cy),
        }

    def _hit(self, pos):
        rw = self._rect_widget()
        if rw is None:
            return None
        pf = QtCore.QPointF(pos)
        for name, hp in self._handles(rw).items():
            if abs(hp.x() - pf.x()) <= self.HANDLE and abs(hp.y() - pf.y()) <= self.HANDLE:
                return name
        if rw.contains(pf):
            return "move"
        return None

    # -- painting -----------------------------------------------------------
    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(24, 24, 24))
        if self._img is None:
            return
        s, ox, oy = self._view()
        iw, ih = self.image_size()
        target = QtCore.QRectF(ox, oy, iw * s, ih * s)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        p.drawImage(target, self._img)

        rw = self._rect_widget()
        if rw is None:
            return
        shade = QtGui.QColor(0, 0, 0, 150)
        p.fillRect(QtCore.QRectF(target.left(), target.top(), target.width(), rw.top() - target.top()), shade)
        p.fillRect(QtCore.QRectF(target.left(), rw.bottom(), target.width(), target.bottom() - rw.bottom()), shade)
        p.fillRect(QtCore.QRectF(target.left(), rw.top(), rw.left() - target.left(), rw.height()), shade)
        p.fillRect(QtCore.QRectF(rw.right(), rw.top(), target.right() - rw.right(), rw.height()), shade)

        pen = QtGui.QPen(QtGui.QColor(255, 255, 255), 1.5)
        p.setPen(pen)
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(rw)
        pen2 = QtGui.QPen(QtGui.QColor(0, 0, 0), 1.0, QtCore.Qt.DashLine)
        p.setPen(pen2)
        p.drawRect(rw)

        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 1))
        p.setBrush(QtGui.QColor(255, 255, 255))
        for hp in self._handles(rw).values():
            p.drawRect(QtCore.QRectF(hp.x() - 4, hp.y() - 4, 8, 8))

    # -- mouse --------------------------------------------------------------
    _CURSORS = {
        "tl": QtCore.Qt.SizeFDiagCursor,
        "br": QtCore.Qt.SizeFDiagCursor,
        "tr": QtCore.Qt.SizeBDiagCursor,
        "bl": QtCore.Qt.SizeBDiagCursor,
        "t": QtCore.Qt.SizeVerCursor,
        "b": QtCore.Qt.SizeVerCursor,
        "l": QtCore.Qt.SizeHorCursor,
        "r": QtCore.Qt.SizeHorCursor,
        "move": QtCore.Qt.SizeAllCursor,
    }

    def mousePressEvent(self, e):
        if e.button() != QtCore.Qt.LeftButton or self._img is None:
            return
        hit = self._hit(e.position().toPoint())
        x, y = self._to_img(e.position().toPoint())
        if hit:
            # normalise the rectangle so edges/handles keep a stable meaning
            l, r = sorted((self._l, self._r))
            t, b = sorted((self._t, self._b))
            self._l, self._r, self._t, self._b = l, r, t, b
            self._mode = hit
            if hit == "move":
                self._move_off = (x - l, y - t)
        else:
            self._mode = "new"
            self._l = self._r = x
            self._t = self._b = y
        self.update()

    def mouseMoveEvent(self, e):
        if self._img is None:
            return
        pos = e.position().toPoint()
        if self._mode is None:
            hit = self._hit(pos)
            self.setCursor(self._CURSORS.get(hit, QtCore.Qt.CrossCursor))
            return
        x, y = self._to_img(pos)
        iw, ih = self.image_size()
        m = self._mode
        if m == "new":
            self._r, self._b = x, y
        elif m == "move":
            w = self._r - self._l
            h = self._b - self._t
            nl = min(max(x - self._move_off[0], 0), iw - w)
            nt = min(max(y - self._move_off[1], 0), ih - h)
            self._l, self._t, self._r, self._b = nl, nt, nl + w, nt + h
        else:
            if "l" in m:
                self._l = x
            if "r" in m:
                self._r = x
            if "t" in m:
                self._t = y
            if "b" in m:
                self._b = y
        self.update()
        self.rectChanged.emit()

    def mouseReleaseEvent(self, e):
        if e.button() != QtCore.Qt.LeftButton or self._mode is None:
            return
        was_new = self._mode == "new"
        self._mode = None
        if self._l is not None:
            l, r = sorted((self._l, self._r))
            t, b = sorted((self._t, self._b))
            self._l, self._r, self._t, self._b = l, r, t, b
            if was_new and (r - l < 2 or b - t < 2):
                self._l = self._t = self._r = self._b = None
        self.update()
        self.rectChanged.emit()


# --------------------------------------------------------------------------- #
# Dialog
# --------------------------------------------------------------------------- #
class _CropDialog(QtWidgets.QDialog):
    def __init__(self, main_window, initial_rect, orig_read_frame, orig_read_image):
        super().__init__(main_window)
        self.setWindowTitle("Draw crop region")
        self.resize(1000, 720)
        self.main_window = main_window
        self._orig_read_frame = orig_read_frame
        self._orig_read_image = orig_read_image
        self._cap = None
        self.result_rect = None  # normalized (x0, y0, x1, y1) or None
        self._syncing = False

        vp = main_window.video_processor
        self._path = vp.media_path
        self._is_video = vp.file_type == "video"
        self._rotation = getattr(vp, "media_rotation", 0)

        lay = QtWidgets.QVBoxLayout(self)
        self.canvas = _CropCanvas()
        lay.addWidget(self.canvas, 1)

        self.slider = None
        if self._is_video:
            self._cap = cv2.VideoCapture(self._path)
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                self._cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            max_f = max(int(getattr(vp, "max_frame_number", 0)), 0)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("Frame:"))
            self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.slider.setRange(0, max_f)
            self.slider.setValue(min(max(int(vp.current_frame_number), 0), max_f))
            row.addWidget(self.slider, 1)
            self.frame_label = QtWidgets.QLabel("")
            self.frame_label.setMinimumWidth(90)
            row.addWidget(self.frame_label)
            lay.addLayout(row)
            self.slider.valueChanged.connect(self._on_slider)
            self.slider.sliderReleased.connect(
                lambda: self._load_frame(self.slider.value())
            )

        spin_row = QtWidgets.QHBoxLayout()
        self.spins = {}
        for key in ("X", "Y", "W", "H"):
            spin_row.addWidget(QtWidgets.QLabel(key))
            sp = QtWidgets.QSpinBox()
            sp.setRange(0, 99999)
            sp.setKeyboardTracking(False)
            sp.valueChanged.connect(self._on_spin)
            self.spins[key] = sp
            spin_row.addWidget(sp)
        spin_row.addStretch()
        self.size_label = QtWidgets.QLabel("")
        spin_row.addWidget(self.size_label)
        lay.addLayout(spin_row)

        hint = QtWidgets.QLabel(
            "Drag on the image to draw a rectangle. Drag inside it to move it, "
            "drag the handles to resize it. Only this area will be processed."
        )
        hint.setWordWrap(True)
        lay.addWidget(hint)

        btns = QtWidgets.QHBoxLayout()
        full = QtWidgets.QPushButton("Select full frame")
        full.clicked.connect(self._select_full)
        btns.addWidget(full)
        btns.addStretch()
        ok = QtWidgets.QPushButton("Apply")
        ok.setDefault(True)
        ok.clicked.connect(self._accept)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addWidget(ok)
        btns.addWidget(cancel)
        lay.addLayout(btns)

        self.canvas.rectChanged.connect(self._sync_spins)

        first = self.slider.value() if self.slider else 0
        if self._load_frame(first) and initial_rect:
            iw, ih = self.canvas.image_size()
            x0, y0, x1, y1 = initial_rect
            self.canvas.set_rect_px(x0 * iw, y0 * ih, (x1 - x0) * iw, (y1 - y0) * ih)
            self._sync_spins()

    # -- frames -------------------------------------------------------------
    def _on_slider(self, value):
        if self.slider.isSliderDown():
            return  # loaded on release (seeking while dragging is slow)
        self._load_frame(value)

    def _load_frame(self, n):
        frame = None
        try:
            if self._is_video and self._cap is not None:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
                ret, frame = self._orig_read_frame(self._cap, self._rotation)
                if not ret:
                    frame = None
            else:
                frame = self._orig_read_image(self._path)
        except Exception:
            traceback.print_exc()
            frame = None
        if frame is None:
            return False

        rgb = np.ascontiguousarray(frame[..., ::-1])
        h, w = rgb.shape[:2]
        qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        old = self.canvas.image_size()
        rect = self.canvas.rect_px()
        self.canvas.set_image(qimg)
        if rect and old != (w, h) and old[0]:
            sx, sy = w / old[0], h / old[1]
            self.canvas.set_rect_px(rect[0] * sx, rect[1] * sy, rect[2] * sx, rect[3] * sy)
        for key, sp in self.spins.items():
            sp.setMaximum(w if key in ("X", "W") else h)
        if self.slider is not None:
            self.frame_label.setText(f"{n} / {self.slider.maximum()}")
        self._sync_spins()
        return True

    # -- rect <-> spin boxes ------------------------------------------------
    def _sync_spins(self):
        self._syncing = True
        try:
            r = self.canvas.rect_px()
            vals = r if r else (0, 0, 0, 0)
            for (key, sp), v in zip(self.spins.items(), vals):
                sp.setValue(v)
            iw, ih = self.canvas.image_size()
            if r and r[2] > 0 and r[3] > 0:
                ow, oh = r[2] - r[2] % 2, r[3] - r[3] % 2
                self.size_label.setText(f"Output size: {ow} x {oh}  (source {iw} x {ih})")
            else:
                self.size_label.setText(f"No selection  (source {iw} x {ih})")
        finally:
            self._syncing = False

    def _on_spin(self, _v):
        if self._syncing:
            return
        x, y, w, h = (self.spins[k].value() for k in ("X", "Y", "W", "H"))
        if w > 0 and h > 0:
            self.canvas.set_rect_px(x, y, w, h)
            self._sync_spins()

    def _select_full(self):
        iw, ih = self.canvas.image_size()
        self.canvas.set_rect_px(0, 0, iw, ih, emit=True)

    # -- result -------------------------------------------------------------
    def _accept(self):
        r = self.canvas.rect_px()
        iw, ih = self.canvas.image_size()
        if r and r[2] >= 2 and r[3] >= 2 and iw and ih:
            self.result_rect = _valid_rect(
                (r[0] / iw, r[1] / ih, (r[0] + r[2]) / iw, (r[1] + r[3]) / ih)
            )
        else:
            self.result_rect = None
        self.accept()

    def done(self, code):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        super().done(code)


# --------------------------------------------------------------------------- #
# Extension
# --------------------------------------------------------------------------- #
class CropRegionExtension:
    def __init__(self, main_window):
        self.mw = main_window
        self.enabled = False
        self.use_global = False
        self.global_rect = None
        self.per_file = {}
        self._cfg_path = main_window.project_root_path / "extensions" / CONFIG_NAME
        self._last_path_seen = None
        self._patched = False

        self._load_config()
        self._install_patches()

    # -- persistence ----------------------------------------------------------
    def _load_config(self):
        try:
            if self._cfg_path.exists():
                data = json.loads(self._cfg_path.read_text(encoding="utf-8"))
                self.enabled = bool(data.get("enabled", False))
                self.use_global = bool(data.get("use_global", False))
                self.global_rect = _valid_rect(data.get("global")) if data.get("global") else None
                for k, v in (data.get("per_file") or {}).items():
                    r = _valid_rect(v)
                    if r:
                        self.per_file[k] = r
        except Exception as e:
            print(f"[CROP] Could not read {self._cfg_path.name}: {e}")

    def _save_config(self):
        try:
            data = {
                "enabled": self.enabled,
                "use_global": self.use_global,
                "global": list(self.global_rect) if self.global_rect else None,
                "per_file": {k: list(v) for k, v in self.per_file.items()},
            }
            self._cfg_path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except Exception as e:
            print(f"[CROP] Could not save crop settings: {e}")

    # -- state ----------------------------------------------------------------
    def _vp(self):
        return getattr(self.mw, "video_processor", None)

    def _rect_for_media(self):
        if not self.enabled:
            return None
        if self.use_global:
            return self.global_rect
        vp = self._vp()
        if vp is None or not vp.media_path:
            return None
        return self.per_file.get(_norm_path(vp.media_path))

    # -- patches --------------------------------------------------------------
    def _install_patches(self):
        # If the extension is loaded twice, patch the ORIGINAL functions only.
        self._orig_read_frame = getattr(
            misc_helpers.read_frame, "_crop_orig", misc_helpers.read_frame
        )
        self._orig_read_image = getattr(
            misc_helpers.read_image_file, "_crop_orig", misc_helpers.read_image_file
        )
        ext = self

        def read_frame(capture_obj, media_rotation=0, preview_target_height=None):
            rect = None
            try:
                vp = ext._vp()
                if vp is not None and (
                    capture_obj is vp.media_capture
                    or _caller_file() in _CAPTURE_CROP_CALLERS
                ):
                    rect = ext._rect_for_media()
            except Exception:
                rect = None
            if rect is None:
                return ext._orig_read_frame(
                    capture_obj, media_rotation, preview_target_height
                )
            ret, frame = ext._orig_read_frame(capture_obj, media_rotation, None)
            if not ret or frame is None:
                return ret, frame
            try:
                frame = resize_to_height(crop_frame(frame, rect), preview_target_height)
            except Exception:
                traceback.print_exc()
            return ret, frame

        def read_image_file(image_path):
            frame = ext._orig_read_image(image_path)
            if frame is None:
                return frame
            try:
                vp = ext._vp()
                if (
                    vp is not None
                    and vp.media_path
                    and _norm_path(image_path) == _norm_path(vp.media_path)
                    and _caller_file() in _IMAGE_CROP_CALLERS
                ):
                    rect = ext._rect_for_media()
                    if rect is not None:
                        frame = crop_frame(frame, rect)
            except Exception:
                traceback.print_exc()
            return frame

        read_frame._crop_orig = self._orig_read_frame
        read_image_file._crop_orig = self._orig_read_image
        misc_helpers.read_frame = read_frame
        misc_helpers.read_image_file = read_image_file

        # FFmpeg FPS-cap recording path (frames come from a pipe, not from read_frame)
        vp = self._vp()
        self._orig_ffmpeg_read = None
        if vp is not None and hasattr(vp, "_read_frame_from_ffmpeg_input_stream"):
            self._orig_ffmpeg_read = getattr(
                vp._read_frame_from_ffmpeg_input_stream,
                "_crop_orig",
                vp._read_frame_from_ffmpeg_input_stream,
            )
            orig = self._orig_ffmpeg_read

            def ffmpeg_read():
                # A prefetched frame was already cropped when it was first read.
                was_prefetched = vp.ffmpeg_input_prefetched_frame is not None
                ret, frame = orig()
                if was_prefetched or not ret or frame is None:
                    return ret, frame
                rect = ext._rect_for_media()
                if rect is not None:
                    try:
                        frame = crop_frame(frame, rect)
                    except Exception:
                        traceback.print_exc()
                return ret, frame

            ffmpeg_read._crop_orig = orig
            vp._read_frame_from_ffmpeg_input_stream = ffmpeg_read

        self._patched = True
        print("[CROP] Crop Region extension active.")

    def _remove_patches(self):
        if not self._patched:
            return
        try:
            misc_helpers.read_frame = self._orig_read_frame
            misc_helpers.read_image_file = self._orig_read_image
            vp = self._vp()
            if vp is not None and self._orig_ffmpeg_read is not None:
                vp._read_frame_from_ffmpeg_input_stream = self._orig_ffmpeg_read
        except Exception:
            pass
        self._patched = False

    # -- actions --------------------------------------------------------------
    def _refresh_pipeline(self):
        """Throw away cached full-size frames and redraw the current frame."""
        vp = self._vp()
        if vp is None:
            return
        try:
            if vp.processing or getattr(vp, "is_processing_segments", False):
                vp.stop_processing()
            vp._cancel_single_frame_preview_state()
            vp._clear_single_frame_preview_caches()
            if vp.media_path:
                vp.process_current_frame(fit_on_complete=True)
        except Exception:
            traceback.print_exc()

    def open_dialog(self):
        vp = self._vp()
        if vp is None or not vp.media_path:
            QtWidgets.QMessageBox.information(
                self.mw, "Crop", "Load a target video or image first."
            )
            return
        if vp.file_type not in ("video", "image"):
            QtWidgets.QMessageBox.information(
                self.mw, "Crop", "Cropping is only available for videos and images."
            )
            return
        try:
            if vp.processing or getattr(vp, "is_processing_segments", False):
                vp.stop_processing()
        except Exception:
            pass

        initial = (
            self.global_rect
            if self.use_global
            else self.per_file.get(_norm_path(vp.media_path))
        )
        dlg = _CropDialog(self.mw, initial, self._orig_read_frame, self._orig_read_image)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        self._store_rect(dlg.result_rect)
        self.enabled = dlg.result_rect is not None
        self._save_config()
        self._update_ui()
        self._refresh_pipeline()

    def reset_crop(self):
        self._store_rect(None)
        self._save_config()
        self._update_ui()
        self._refresh_pipeline()

    def _store_rect(self, rect):
        vp = self._vp()
        if self.use_global:
            self.global_rect = rect
        elif vp is not None and vp.media_path:
            key = _norm_path(vp.media_path)
            if rect:
                self.per_file[key] = rect
            else:
                self.per_file.pop(key, None)

    def _on_enable_toggled(self, state):
        self.enabled = bool(state)
        self._save_config()
        self._update_ui()
        self._refresh_pipeline()

    def _on_global_toggled(self, state):
        self.use_global = bool(state)
        self._save_config()
        self._update_ui()
        self._refresh_pipeline()

    # -- UI -------------------------------------------------------------------
    def build_tab(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)

        info = QtWidgets.QLabel(
            "Draw a rectangle on a frame of the loaded video/image. "
            "Only that area is processed, previewed and saved."
        )
        info.setWordWrap(True)
        lay.addWidget(info)

        self.chk_enable = QtWidgets.QCheckBox("Enable crop")
        self.chk_enable.setChecked(self.enabled)
        self.chk_enable.toggled.connect(self._on_enable_toggled)
        lay.addWidget(self.chk_enable)

        self.chk_global = QtWidgets.QCheckBox("Same crop for all media files")
        self.chk_global.setChecked(self.use_global)
        self.chk_global.toggled.connect(self._on_global_toggled)
        lay.addWidget(self.chk_global)

        btn_draw = QtWidgets.QPushButton("Draw crop on current frame...")
        btn_draw.clicked.connect(self.open_dialog)
        lay.addWidget(btn_draw)

        btn_reset = QtWidgets.QPushButton("Reset crop (full frame)")
        btn_reset.clicked.connect(self.reset_crop)
        lay.addWidget(btn_reset)

        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        note = QtWidgets.QLabel(
            "Thumbnails and the timeline keep showing the full frame. "
            "Changing the crop stops any running playback/recording."
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch()

        self._timer = QtCore.QTimer(tab)
        self._timer.setInterval(700)
        self._timer.timeout.connect(self._poll_media)
        self._timer.start()
        self._update_ui()
        return tab

    def _poll_media(self):
        vp = self._vp()
        path = vp.media_path if vp is not None else None
        if path != self._last_path_seen:
            self._last_path_seen = path
            self._update_ui()

    def _update_ui(self):
        if not hasattr(self, "status"):
            return
        for chk, val in ((self.chk_enable, self.enabled), (self.chk_global, self.use_global)):
            chk.blockSignals(True)
            chk.setChecked(val)
            chk.blockSignals(False)

        vp = self._vp()
        name = os.path.basename(vp.media_path) if vp is not None and vp.media_path else None
        rect = (
            self.global_rect
            if self.use_global
            else (self.per_file.get(_norm_path(vp.media_path)) if name else None)
        )
        lines = [f"Media: {name or '(none loaded)'}"]
        if rect:
            lines.append(
                "Crop: %.1f%%-%.1f%% horizontally, %.1f%%-%.1f%% vertically%s"
                % (
                    rect[0] * 100,
                    rect[2] * 100,
                    rect[1] * 100,
                    rect[3] * 100,
                    "" if self.enabled else " (disabled)",
                )
            )
        else:
            lines.append("Crop: none (full frame)")
        self.status.setText("\n".join(lines))

    # -- hooks ----------------------------------------------------------------
    def on_frame_processed(self, frame):
        pass  # nothing to do here: the crop is applied before processing

    def on_app_close(self):
        self._save_config()
        self._remove_patches()


def setup(main_window):
    ext = CropRegionExtension(main_window)
    tab = ext.build_tab()
    add_tab = getattr(main_window, "add_parameter_tab", None)
    if add_tab is not None:
        add_tab(tab, "Crop")
    else:
        main_window.tabWidget.addTab(tab, "Crop")
    return ext
