"""Records what OpenCV and numpy answer, for crates/vs-cv/tests/agree.rs.

    python tools/record_cv.py <Python app's folder> crates/vs-cv/tests/cases

Pictures are kept as PNG files; a picture answer is its size, type and CRC, so
one different pixel shows. Numbers are kept exactly (repr)."""
import json
import os
import sys
import zlib

import cv2
import numpy as np

OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(1222)
rows = []


def sig(a):
    a = np.ascontiguousarray(a)
    return "%s %s %08x" % ("x".join(map(str, a.shape)), a.dtype, zlib.crc32(a.tobytes()))


def put(fn, args, out):
    rows.append({"fn": fn, "args": args, "out": out})


def scene(w, h, seed):
    r = np.random.default_rng(seed)
    img = np.full((h, w, 3), r.integers(40, 200, 3), np.uint8)
    for _ in range(14):
        c = tuple(int(v) for v in r.integers(0, 256, 3))
        x, y = int(r.integers(0, w)), int(r.integers(0, h))
        if r.random() < .5:
            cv2.circle(img, (x, y), int(r.integers(4, 30)), c, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x, y), (x + int(r.integers(5, 50)), y + int(r.integers(5, 40))), c, -1)
    n = r.normal(0, 4, img.shape)
    return np.clip(img + n, 0, 255).astype(np.uint8)


PICS = {"a": scene(211, 157, 1), "b": scene(211, 157, 2), "c": scene(640, 480, 3)}
for k, v in PICS.items():
    cv2.imwrite(os.path.join(OUT, k + ".png"), v)
    put("decode", [k], sig(cv2.imread(os.path.join(OUT, k + ".png"))))

for k, img in PICS.items():
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    put("gray", [k], sig(g))
    for code in (40, 44, 4):
        put("cvt", [k, code], sig(cv2.cvtColor(img, code)))
    put("lab2bgr", [k], sig(cv2.cvtColor(cv2.cvtColor(img, 44), 56)))
    for n in (3, 5, 9, 51):
        put("gauss", [k, n], sig(cv2.GaussianBlur(img, (n, n), 0)))
        put("gauss_g", [k, n], sig(cv2.GaussianBlur(g, (n, n), 0)))
        put("gauss_f", [k, n], sig(cv2.GaussianBlur(g.astype(np.float32), (n, n), 0)))
    for n in (3, 5, 9):
        put("median", [k, n], sig(cv2.medianBlur(img, n)))
        for op in range(4):
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
            for it in (1, 2):
                o = (cv2.erode(img, se, iterations=it) if op == 0 else cv2.dilate(img, se, iterations=it)
                     if op == 1 else cv2.morphologyEx(img, op, se, iterations=it))
                put("morph", [k, op, n, it], sig(o))
    put("clahe", [k, 2.0], sig(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)))
    t, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    put("otsu", [k], [t, sig(m)])
    put("adaptive", [k, 31, -3.5], sig(cv2.adaptiveThreshold(g, 255, 1, 0, 31, -3.5)))
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    put("sobel", [k], sig(cv2.magnitude(gx, gy)))
    put("laplacian", [k], sig(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F, ksize=3)))
    put("divide", [k], sig(cv2.divide(g, cv2.GaussianBlur(g, (51, 51), 0), scale=128)))
    for inter in (1, 2, 3):
        for (w, h) in ((64, 48), (100, 77), (W * 2, H * 2)):
            put("resize", [k, w, h, inter], sig(cv2.resize(img, (w, h), interpolation=inter)))
        put("rescale", [k, .5, inter], sig(cv2.resize(g, None, fx=.5, fy=.5, interpolation=inter)))
    for flags in (1, 17):
        for b in (0, 1):
            M = np.float32([[.98, -.17, 12.3], [.17, .98, -7.6]])
            put("warp", [k, M.astype(float).tolist(), 180, 140, flags, b],
                sig(cv2.warpAffine(img, M, (180, 140), flags=flags, borderMode=b)))
    q = np.float32([[20.5, 11.25], [150.75, 30.5], [140.5, 120.25], [10.25, 100.5]])
    d = np.float32([[0, 0], [130, 0], [130, 89], [0, 89]])
    P = cv2.getPerspectiveTransform(q, d)
    put("perspective", [k, q.astype(float).tolist(), d.astype(float).tolist()],
        [P.ravel().tolist(), sig(cv2.warpPerspective(img, P, (131, 90), flags=1)),
         cv2.perspectiveTransform(q.reshape(-1, 1, 2), P).ravel().astype(float).tolist()])
    # a region: what lies around it must not reach the answer
    x, y, w, h = 31, 17, 90, 71
    r = img[y:y + h, x:x + w]
    put("roi_gauss", [k, x, y, w, h], sig(cv2.GaussianBlur(r, (9, 9), 0)))
    put("roi_median", [k, x, y, w, h], sig(cv2.medianBlur(r, 5)))
    put("roi_morph", [k, x, y, w, h], sig(cv2.morphologyEx(r, 2, np.ones((5, 5), np.uint8))))
    put("roi_sobel", [k, x, y, w, h], sig(cv2.Sobel(cv2.cvtColor(r, 6).astype(np.float32), 5, 1, 0, ksize=3)))
    tpl = g[40:75, 50:95]
    for method in (0, 5):
        res = cv2.matchTemplate(g, tpl, method)
        mn, mx, a, b = cv2.minMaxLoc(res)
        put("match", [k, method], [sig(res), mn, mx, list(a), list(b)])
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
    put("components", [k], [sig(lab), st.ravel().tolist(), ce.ravel().tolist()])
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for i, c in enumerate(cs[:40]):
        b = cv2.minAreaRect(c)
        put("contour", [k, i, len(cs)], [zlib.crc32(c.tobytes()), cv2.contourArea(c),
            [*b[0], *b[1], b[2]], list(cv2.boundingRect(c)),
            [v for t_ in cv2.fitEllipse(c.reshape(-1, 2).astype(np.float32)) for v in np.ravel(t_).tolist()]
            if len(c) >= 6 else None])
    put("inrange", [k], sig(cv2.inRange(cv2.cvtColor(img, 40), (10, 60, 40), (90, 255, 255))))
    put("eigen", [k], sig(cv2.cornerMinEigenVal(g, 5)))
    dr = img.copy()
    cv2.rectangle(dr, (10, 12), (90, 70), (255, 111, 31), 3, cv2.LINE_AA)
    cv2.line(dr, (5, 5), (150, 99), (0, 200, 9), 2, cv2.LINE_AA)
    cv2.polylines(dr, [np.int32([[9, 80], [60, 90], [40, 130]])], True, (4, 5, 250), 2, cv2.LINE_AA)
    cv2.circle(dr, (100, 80), 33, (1, 2, 3), 2, cv2.LINE_AA)
    cv2.drawMarker(dr, (120, 40), (9, 99, 199), cv2.MARKER_CROSS, 18, 2)
    cv2.fillPoly(dr, [np.int32([[150, 20], [180, 30], [160, 60]])], (77, 66, 55))
    cv2.putText(dr, "OK  12.5 mm", (12, 60), cv2.FONT_HERSHEY_SIMPLEX, .73, (255, 255, 255), 2, cv2.LINE_AA)
    put("draw", [k], sig(dr))
    for scale, th in ((.35, 1), (1.0, 1), (1.7, 4)):
        put("text_size", ["Hg 0.55 OK", scale, th],
            list(cv2.getTextSize("Hg 0.55 OK", cv2.FONT_HERSHEY_SIMPLEX, scale, th)[0]))
    kp, des = cv2.SIFT_create(800).detectAndCompute(g, None)
    put("sift", [k, 800], [sig(des), [float(v) for q_ in kp[:50] for v in q_.pt], len(kp)])
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 4.0, 1.0)
    M[:, 2] += (3.3, -2.1)
    g2 = cv2.warpAffine(g, M, (W, H), borderMode=1)
    kp2, des2 = cv2.SIFT_create(800).detectAndCompute(g2, None)
    good = [p[0] for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des2, k=2)
            if len(p) == 2 and p[0].distance < .75 * p[1].distance]
    src = np.float32([kp[m_.queryIdx].pt for m_ in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m_.trainIdx].pt for m_ in good]).reshape(-1, 1, 2)
    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    Hm, hin = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    wm = A.astype(np.float32).copy()
    cc, wm = cv2.findTransformECC(g, g2, wm, cv2.MOTION_EUCLIDEAN, (3, 30, 1e-5), None, 5)
    put("pose", [k, M.tolist()], [len(good), A.ravel().tolist(), int(inl.sum()), Hm.ravel().tolist(),
                                  int(hin.sum()), wm.ravel().astype(float).tolist()])
put("absdiff", ["a", "b"], sig(cv2.absdiff(PICS["a"], PICS["b"])))
put("weighted", ["a", "b"], sig(cv2.addWeighted(PICS["a"], 2.0, PICS["b"], -1.0, 0)))

# ---------------------------------------------------------------- numpy
for n in (1, 2, 3, 7, 8, 9, 15, 16, 17, 33, 127, 128, 129, 200, 1000, 4097, 20000):
    for scale in (1.0, 255.0):
        a = (rng.random(n) * scale).astype(np.float32)
        if n > 3 and scale > 1:
            a = np.round(a / 16)                    # many equal values
        out = [float(a.sum()), float(a.mean()), float(a.std()), float(np.median(a)),
               float(np.percentile(a, 99.5)), [float(v) for v in np.percentile(a, (10, 90))],
               (np.gradient(a).astype(float).tolist() if 1 < n < 40 else None),
               zlib.crc32(np.argsort(a).astype(np.int64).tobytes())]
        put("f32", [a.astype(float).tolist()], out)
        b = rng.random(n) * scale
        put("f64", [b.tolist()], [float(b.sum()), float(b.mean()), float(b.std()),
                                  float(b.std(ddof=1)) if n > 1 else None, float(np.median(b))])
        u = rng.integers(0, int(scale) + 1, n).astype(np.uint8)
        put("u8", [u.tolist()], [float(u.mean()), float(u.std()), float(np.median(u)),
                                 float(np.percentile(u, 90)), float(np.percentile(u, 60))])
for a, b, n in ((0, 2 * np.pi, 48), (.45, 1.0, 48), (3.3, 91.7, 176), (-25.0, 25.0, 51)):
    put("linspace", [a, b, n], np.linspace(a, b, n).tolist())
for a, b, s in ((-5, 5 + 1e-9, 1.0), (-7.5, 7.5 + 1e-9, .9375), (.1, 2.0, .3)):
    put("arange", [a, b, s], np.arange(a, b, s).tolist())
r0 = np.random.default_rng(0)
seq = []
for i in range(400):
    n = 3 + i % 40
    k = 2 + i % 2
    seq.append([n, k, r0.choice(n, size=k, replace=False).tolist(), [int(r0.integers(1 + j)) for j in range(4)]])
put("rng", [], seq)
for i in range(300):
    n = int(rng.integers(2, 14))
    ang = rng.random() * 6.3
    t = np.sort(rng.random(n)) * 100
    p = np.column_stack([t * np.cos(ang), t * np.sin(ang)]) + rng.normal(0, .5 if i % 3 else 0, (n, 2)) + 50
    if i % 10 == 0:
        p[:, i % 20 // 10] = 7.0                     # exactly level or upright
    c = p - p.mean(axis=0)
    put("svd", [c.tolist()], np.linalg.svd(c)[2][0].tolist())
with open(os.path.join(OUT, "cv.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "answers")
