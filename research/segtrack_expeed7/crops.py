# SPDX-License-Identifier: MIT
# Copyright (c) 2026 everburstSun
"""Calibration and test crops, cut as the two networks see them (OpenCV's TrackerNano, segtrack.PicoSAM3)."""
import os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.environ['SEGTRACK'], 'tools'))
import segtrack
SEARCH = int(os.environ.get('SEARCH', 159))     # side of NanoTrack's search picture: 255 as trained, or 127 + 16 n
DATA = os.environ['DATA']                      # vtest.avi and a few stills from OpenCV's samples/data

def frames(n, start=0, step=1, width=640):
    cap = cv2.VideoCapture(os.path.join(DATA, 'vtest.avi')); out = []; cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(n * step):
        ok, f = cap.read()
        if not ok: break
        if i % step == 0: out.append(cv2.resize(f, (width, round(f.shape[0] * width / f.shape[1] / 2) * 2), interpolation=cv2.INTER_AREA))
    return out

def sub(img, cx, cy, size, to):
    """TrackerNanoImpl::getSubwindow, RGB."""
    c = (size + 1) // 2; x0, y0 = int(cx) - c, int(cy) - c; h, w = img.shape[:2]
    l, t, r, b = max(0, -x0), max(0, -y0), max(0, x0 + size - w), max(0, y0 + size - h)
    if l or t or r or b: img = cv2.copyMakeBorder(img, t, b, l, r, cv2.BORDER_CONSTANT, value=cv2.mean(img)[:3])
    x0, y0 = x0 + l, y0 + t
    return cv2.cvtColor(cv2.resize(img[y0:y0 + size, x0:x0 + size], (to, to)), cv2.COLOR_BGR2RGB)

def nano_size(w, h): return float(np.sqrt((w + .5 * int(w + h)) * (h + .5 * int(w + h))))
def template(img, box):
    x, y, w, h = box; return sub(img, x + w / 2, y + h / 2, int(np.sqrt((w + .5 * (w + h)) * (h + .5 * (w + h)))), 127)
def search(img, box):
    x, y, w, h = box; return sub(img, x + w / 2, y + h / 2, int(nano_size(w, h) * (2 if SEARCH == 255 else SEARCH / 127)), SEARCH)
def pico_crop(img, box):
    P = segtrack.PicoSAM3; x1, y1, x2, y2 = P.crop_box(box, img.shape[1], img.shape[0]); c = img[y1:y2, x1:x2]
    big = c.shape[0] > 96 or c.shape[1] > 96
    return cv2.cvtColor(cv2.resize(c, (96, 96), interpolation=cv2.INTER_AREA if big else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
