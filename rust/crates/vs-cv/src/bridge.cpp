// OpenCV behind plain C functions. A picture is a Pic: a cv::Mat header and,
// for a region of another picture, the picture that owns the pixels. A region
// is made as a header of its own, NOT as a cv::Mat sub-matrix: a filter on a
// sub-matrix reads the pixels around it, one on a numpy slice does not.
#include <opencv2/calib.hpp>
#include <opencv2/dnn_superres.hpp>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/features.hpp>
#include <opencv2/geometry.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/objdetect/barcode.hpp>
#include <opencv2/video.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/wechat_qrcode.hpp>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using cv::Mat;
struct Pic { Mat m; Mat keep; };

static thread_local std::string g_err;

#define TRY(...) \
    try __VA_ARGS__ \
    catch (const cv::Exception& e) { g_err = e.what(); return 0; } \
    catch (const std::exception& e) { g_err = e.what(); return 0; }

static Pic* own(Mat m) { return new Pic{m, Mat()}; }
#define PIC(...) TRY({ Mat out; __VA_ARGS__; return own(out); })
#define OK(...) TRY({ __VA_ARGS__; return 1; })

extern "C" {
const char* vs_error() { return g_err.c_str(); }
void vs_free(Pic* p) { delete p; }
Pic* vs_new(int rows, int cols, int type) { PIC(out = Mat::zeros(rows, cols, type)) }
Pic* vs_clone(const Pic* p) { PIC(out = p->m.clone()) }
Pic* vs_share(const Pic* p) { TRY({ return new Pic{p->m, p->keep}; }) }
Pic* vs_roi(const Pic* p, int x, int y, int w, int h) {
    TRY({
        CV_Assert(x >= 0 && y >= 0 && w >= 0 && h >= 0 && x + w <= p->m.cols && y + h <= p->m.rows);
        Mat keep = p->keep.empty() ? p->m : p->keep;
        if (w == 0 || h == 0) return new Pic{Mat(h, w, p->m.type()), Mat()};
        return new Pic{Mat(h, w, p->m.type(), (void*)(p->m.ptr(y) + x * p->m.elemSize()), p->m.step), keep};
    })
}
// 1 when nobody else can see these pixels
int vs_unique(const Pic* p) { return p->keep.empty() && p->m.u && p->m.u->refcount == 1; }
void vs_info(const Pic* p, int* rows, int* cols, int* type, size_t* step, unsigned char** data) {
    *rows = p->m.rows; *cols = p->m.cols; *type = p->m.type();
    *step = p->m.empty() ? 0 : (size_t)p->m.step; *data = p->m.data;
}

Pic* vs_imdecode(const unsigned char* d, size_t n, int flags) {
    PIC(out = cv::imdecode(Mat(1, (int)n, CV_8U, (void*)d), flags))
}
int vs_imencode(const char* ext, const Pic* p, const int* params, int n,
                void (*put)(void*, const unsigned char*, size_t), void* to) {
    TRY({
        std::vector<unsigned char> buf;
        if (!cv::imencode(ext, p->m, buf, std::vector<int>(params, params + n))) { g_err = ""; return 0; }
        put(to, buf.data(), buf.size());
        return 1;
    })
}

Pic* vs_cvt(const Pic* p, int code) { PIC(cv::cvtColor(p->m, out, code)) }
Pic* vs_gaussian(const Pic* p, int kw, int kh, double sigma) { PIC(cv::GaussianBlur(p->m, out, {kw, kh}, sigma)) }
Pic* vs_median(const Pic* p, int k) { PIC(cv::medianBlur(p->m, out, k)) }
Pic* vs_add_weighted(const Pic* a, double wa, const Pic* b, double wb, double g) { PIC(cv::addWeighted(a->m, wa, b->m, wb, g, out)) }
Pic* vs_clahe(const Pic* p, double clip, int gx, int gy) { PIC(cv::createCLAHE(clip, {gx, gy})->apply(p->m, out)) }
Pic* vs_threshold(const Pic* p, double t, double mx, int type, double* used) { PIC(*used = cv::threshold(p->m, out, t, mx, type)) }
Pic* vs_adaptive(const Pic* p, double mx, int method, int type, int block, double c) { PIC(cv::adaptiveThreshold(p->m, out, mx, method, type, block, c)) }
Pic* vs_element(int shape, int kw, int kh) { PIC(out = cv::getStructuringElement(shape, {kw, kh})) }
Pic* vs_morph(const Pic* p, int op, const Pic* k, int it) {
    PIC(if (op == cv::MORPH_ERODE) cv::erode(p->m, out, k->m, {-1, -1}, it);
        else if (op == cv::MORPH_DILATE) cv::dilate(p->m, out, k->m, {-1, -1}, it);
        else cv::morphologyEx(p->m, out, op, k->m, {-1, -1}, it))
}
Pic* vs_sobel(const Pic* p, int depth, int dx, int dy, int k) { PIC(cv::Sobel(p->m, out, depth, dx, dy, k)) }
Pic* vs_laplacian(const Pic* p, int depth, int k) { PIC(cv::Laplacian(p->m, out, depth, k)) }
Pic* vs_magnitude(const Pic* a, const Pic* b) { PIC(cv::magnitude(a->m, b->m, out)) }
Pic* vs_not(const Pic* a) { PIC(cv::bitwise_not(a->m, out)) }
Pic* vs_binary(int op, const Pic* a, const Pic* b, double scale) {
    PIC(switch (op) {
        case 0: cv::absdiff(a->m, b->m, out); break;
        case 1: cv::subtract(a->m, b->m, out); break;
        case 2: cv::min(a->m, b->m, out); break;
        case 3: cv::max(a->m, b->m, out); break;
        case 4: cv::divide(a->m, b->m, out, scale); break;
        case 5: cv::bitwise_or(a->m, b->m, out); break;
        case 6: cv::bitwise_and(a->m, b->m, out); break;
        default: CV_Error(cv::Error::StsBadArg, "operation");
    })
}
Pic* vs_in_range(const Pic* p, const double* lo, const double* hi) {
    PIC(cv::inRange(p->m, cv::Scalar(lo[0], lo[1], lo[2]), cv::Scalar(hi[0], hi[1], hi[2]), out))
}
Pic* vs_resize(const Pic* p, int w, int h, double fx, double fy, int inter) { PIC(cv::resize(p->m, out, {w, h}, fx, fy, inter)) }
Pic* vs_border(const Pic* p, int t, int b, int l, int r, int type, double v) { PIC(cv::copyMakeBorder(p->m, out, t, b, l, r, type, cv::Scalar::all(v))) }
Pic* vs_warp_affine(const Pic* p, const double* m, int w, int h, int flags, int border) {
    PIC(cv::warpAffine(p->m, out, Mat(2, 3, CV_64F, (void*)m), {w, h}, flags, border))
}
Pic* vs_warp_perspective(const Pic* p, const double* m, int w, int h, int flags, int border) {
    PIC(cv::warpPerspective(p->m, out, Mat(3, 3, CV_64F, (void*)m), {w, h}, flags, border))
}
Pic* vs_remap(const Pic* p, const Pic* a, const Pic* b, int inter, int border) { PIC(cv::remap(p->m, out, a->m, b ? b->m : Mat(), inter, border)) }
Pic* vs_match(const Pic* p, const Pic* t, int method) { PIC(cv::matchTemplate(p->m, t->m, out, method)) }
int vs_min_max(const Pic* p, double* mn, double* mx, int* at) {
    OK(cv::Point a; cv::Point b; cv::minMaxLoc(p->m, mn, mx, &a, &b); at[0] = a.x; at[1] = a.y; at[2] = b.x; at[3] = b.y)
}
Pic* vs_components(const Pic* p, int conn, Pic** stats, Pic** cent) {
    PIC(Mat s; Mat c; cv::connectedComponentsWithStats(p->m, out, s, c, conn, CV_32S); *stats = own(s); *cent = own(c))
}
Pic* vs_min_eigen(const Pic* p, int block) { PIC(cv::cornerMinEigenVal(p->m, out, block)) }

int vs_perspective_from(const float* src, const float* dst, double* m) {
    OK(Mat r = cv::getPerspectiveTransform(Mat(4, 1, CV_32FC2, (void*)src), Mat(4, 1, CV_32FC2, (void*)dst)); std::memcpy(m, r.ptr(), 72))
}
int vs_points_perspective(const float* p, int n, const double* m, float* to) {
    OK(Mat out(n, 1, CV_32FC2, to); cv::perspectiveTransform(Mat(n, 1, CV_32FC2, (void*)p), out, Mat(3, 3, CV_64F, (void*)m)))
}
int vs_points_affine(const float* p, int n, const double* m, float* to) {
    OK(Mat out(n, 1, CV_32FC2, to); cv::transform(Mat(n, 1, CV_32FC2, (void*)p), out, Mat(2, 3, CV_64F, (void*)m)))
}
void vs_rotation(float cx, float cy, double angle, double scale, double* m) {
    Mat r = cv::getRotationMatrix2D({cx, cy}, angle, scale); std::memcpy(m, r.ptr(), 48);
}
int vs_invert_affine(const double* m, double* to) {
    OK(Mat r; cv::invertAffineTransform(Mat(2, 3, CV_64F, (void*)m), r); std::memcpy(to, r.ptr(), 48))
}

int vs_contours(const Pic* p, int mode, int method, void (*put)(void*, const int*, int), void* to) {
    OK(std::vector<std::vector<cv::Point>> c; cv::findContours(p->m, c, mode, method);
       for (auto& v : c) put(to, (const int*)v.data(), (int)v.size()))
}
static Mat pts(const int* p, int n) { return Mat(n, 1, CV_32SC2, (void*)p); }
int vs_contour_area(const int* p, int n, double* a) { OK(*a = cv::contourArea(pts(p, n))) }
int vs_min_area_rect(const int* p, int n, float* r) {
    OK(auto b = cv::minAreaRect(pts(p, n)); r[0] = b.center.x; r[1] = b.center.y; r[2] = b.size.width; r[3] = b.size.height; r[4] = b.angle)
}
int vs_min_area_rect_f(const float* p, int n, float* r) {
    OK(auto b = cv::minAreaRect(Mat(n, 1, CV_32FC2, (void*)p)); r[0] = b.center.x; r[1] = b.center.y; r[2] = b.size.width; r[3] = b.size.height; r[4] = b.angle)
}
int vs_bounding_rect(const int* p, int n, int* r) { OK(auto b = cv::boundingRect(pts(p, n)); r[0] = b.x; r[1] = b.y; r[2] = b.width; r[3] = b.height) }
int vs_fit_ellipse(const float* p, int n, float* r) {
    OK(auto b = cv::fitEllipse(Mat(n, 1, CV_32FC2, (void*)p)); r[0] = b.center.x; r[1] = b.center.y; r[2] = b.size.width; r[3] = b.size.height; r[4] = b.angle)
}

// ---- drawing, in place
static cv::Scalar col(const double* c) { return cv::Scalar(c[0], c[1], c[2]); }
int vs_fill_poly(Pic* p, const int* q, int n, const double* c) { OK(cv::fillPoly(p->m, std::vector<Mat>{pts(q, n)}, col(c))) }
int vs_ellipse(Pic* p, int cx, int cy, int ax, int ay, double ang, double a0, double a1, const double* c, int th) {
    OK(cv::ellipse(p->m, {cx, cy}, {ax, ay}, ang, a0, a1, col(c), th))
}
int vs_rectangle(Pic* p, int x0, int y0, int x1, int y1, const double* c, int th, int lt) { OK(cv::rectangle(p->m, cv::Point(x0, y0), cv::Point(x1, y1), col(c), th, lt)) }
int vs_line(Pic* p, int x0, int y0, int x1, int y1, const double* c, int th, int lt) { OK(cv::line(p->m, {x0, y0}, {x1, y1}, col(c), th, lt)) }
int vs_polylines(Pic* p, const int* q, int n, int closed, const double* c, int th, int lt) { OK(cv::polylines(p->m, std::vector<Mat>{pts(q, n)}, closed != 0, col(c), th, lt)) }
int vs_circle(Pic* p, int x, int y, int r, const double* c, int th, int lt) { OK(cv::circle(p->m, {x, y}, r, col(c), th, lt)) }
int vs_marker(Pic* p, int x, int y, const double* c, int kind, int size, int th) { OK(cv::drawMarker(p->m, {x, y}, col(c), kind, size, th)) }
int vs_put_text(Pic* p, const char* t, int x, int y, int font, double s, const double* c, int th, int lt) { OK(cv::putText(p->m, t, {x, y}, font, s, col(c), th, lt)) }
int vs_text_size(const char* t, int font, double s, int th, int* r) { OK(int b = 0; auto z = cv::getTextSize(t, font, s, th, &b); r[0] = z.width; r[1] = z.height; r[2] = b) }

// ---- finding the part
int vs_homography(const float* a, const float* b, int n, double thr, double* m, unsigned char* mask) {
    TRY({
        Mat k; Mat r = cv::findHomography(Mat(n, 1, CV_32FC2, (void*)a), Mat(n, 1, CV_32FC2, (void*)b), cv::RANSAC, thr, k);
        if (r.empty() || k.empty()) { g_err = ""; return 0; }
        std::memcpy(m, r.ptr(), 72);
        for (int i = 0; i < n; i++) mask[i] = k.ptr()[i];
        return 1;
    })
}
int vs_affine_partial(const void* a, const void* b, int n, int f64, int method, double thr, double* m, unsigned char* mask) {
    TRY({
        int t = f64 ? CV_64FC2 : CV_32FC2;
        Mat k; Mat r = cv::estimateAffinePartial2D(Mat(n, 1, t, (void*)a), Mat(n, 1, t, (void*)b), k, method, thr);
        if (r.empty() || k.empty()) { g_err = ""; return 0; }
        std::memcpy(m, r.ptr(), 48);
        for (int i = 0; i < n; i++) mask[i] = k.ptr()[i];
        return 1;
    })
}
int vs_ecc(const Pic* a, const Pic* b, float* warp, int motion, int iters, double eps, int gauss, double* cc) {
    OK(Mat w(2, 3, CV_32F, warp);
       *cc = cv::findTransformECC(a->m, b->m, w, motion, cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, iters, eps), cv::noArray(), gauss))
}
Pic* vs_sift(const Pic* p, int n, void (*put)(void*, float, float), void* to) {
    PIC(std::vector<cv::KeyPoint> k; cv::SIFT::create(n)->detectAndCompute(p->m, cv::noArray(), k, out);
        for (auto& q : k) put(to, q.pt.x, q.pt.y))
}
int vs_knn(const Pic* a, const Pic* b, void (*put)(void*, int, int, float, float, int), void* to) {
    OK(std::vector<std::vector<cv::DMatch>> r; cv::BFMatcher(cv::NORM_L2).knnMatch(a->m, b->m, r, 2);
       for (auto& v : r) if (!v.empty()) put(to, v[0].queryIdx, v[0].trainIdx, v[0].distance, v.size() > 1 ? v[1].distance : 0.f, (int)v.size()))
}

// ---- lens
int vs_undistort_maps(const double* k, const double* d, int nd, int w, int h, Pic** a, Pic** b) {
    OK(Mat x; Mat y; Mat K(3, 3, CV_64F, (void*)k);
       cv::initUndistortRectifyMap(K, Mat(nd, 1, CV_64F, (void*)d), Mat(), K, {w, h}, CV_16SC2, x, y); *a = own(x); *b = own(y))
}
int vs_chessboard(const Pic* g, int cols, int rows, float* to) {
    TRY({
        Mat c;
        bool ok = cv::findChessboardCorners(g->m, {cols, rows}, c, cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
        if (!ok) { g_err = ""; return 0; }
        cv::cornerSubPix(g->m, c, {11, 11}, {-1, -1}, cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 60, 1e-3));
        std::memcpy(to, c.ptr(), sizeof(float) * 2 * cols * rows);
        return 1;
    })
}
int vs_calibrate(const float* obj, const float* img, int views, int per, int w, int h, double* k, double* d, int* nd, double* rms) {
    OK(std::vector<Mat> o; std::vector<Mat> i;
       for (int v = 0; v < views; v++) { o.push_back(Mat(per, 1, CV_32FC3, (void*)obj)); i.push_back(Mat(per, 1, CV_32FC2, (void*)(img + 2 * per * v))); }
       Mat K; Mat D; std::vector<Mat> r; std::vector<Mat> t;
       *rms = cv::calibrateCamera(o, i, {w, h}, K, D, r, t);
       std::memcpy(k, K.ptr(), 72); *nd = (int)D.total(); std::memcpy(d, D.ptr(), 8 * D.total()))
}
int vs_undistort_points(const float* p, int n, const double* k, const double* d, int nd, float* to) {
    OK(Mat out; Mat K(3, 3, CV_64F, (void*)k); cv::undistortPoints(Mat(n, 1, CV_32FC2, (void*)p), out, K, Mat(nd, 1, CV_64F, (void*)d), cv::noArray(), K);
       std::memcpy(to, out.ptr(), 8 * n))
}

// ---- for the part finder
// n boxes of `size` numbers: x, y, w, h, or centre, w, h, angle
int vs_nms(const double* b, int size, const float* s, int n, float limit, int* to, int* kept) {
    OK(std::vector<float> score(s, s + n); std::vector<int> keep;
       if (size == 4) {
           std::vector<cv::Rect2d> r; for (int i = 0; i < n; i++) r.emplace_back(b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]);
           cv::dnn::NMSBoxes(r, score, 0.f, limit, keep);
       } else {
           std::vector<cv::RotatedRect> r;
           for (int i = 0; i < n; i++) { const double* q = b + i * 5; r.emplace_back(cv::Point2f((float)q[0], (float)q[1]), cv::Size2f((float)q[2], (float)q[3]), (float)q[4]); }
           cv::dnn::NMSBoxes(r, score, 0.f, limit, keep);
       }
       std::memcpy(to, keep.data(), keep.size() * sizeof(int)); *kept = (int)keep.size())
}
// the area two turned rectangles share
int vs_shared_area(const float* a, const float* b, double* area) {
    OK(std::vector<cv::Point2f> p;
       cv::rotatedRectangleIntersection(cv::RotatedRect({a[0], a[1]}, {a[2], a[3]}, a[4]), cv::RotatedRect({b[0], b[1]}, {b[2], b[3]}, b[4]), p);
       *area = p.empty() ? 0.0 : cv::contourArea(p))
}

// ---- for the text, code and trained checks
Pic* vs_bilateral(const Pic* p, int d, double sc, double ss) { PIC(cv::bilateralFilter(p->m, out, d, sc, ss)) }
Pic* vs_mix_channels(const Pic* p, const float* m) { PIC(cv::transform(p->m, out, Mat(3, 4, CV_32F, (void*)m))) }
Pic* vs_scale_abs(const Pic* p, double a, double b) { PIC(cv::convertScaleAbs(p->m, out, a, b)) }
Pic* vs_blur(const Pic* p, int k, int border) { PIC(cv::blur(p->m, out, {k, k}, {-1, -1}, border)) }
Pic* vs_rotate(const Pic* p, int code) { PIC(cv::rotate(p->m, out, code)) }
int vs_box_points(const float* r, float* to) {
    OK(Mat b; cv::boxPoints(cv::RotatedRect({r[0], r[1]}, {r[2], r[3]}, r[4]), b); std::memcpy(to, b.ptr(), 32))
}
int vs_in_polygon(const float* p, int n, float x, float y, double* d) {
    OK(*d = cv::pointPolygonTest(Mat(n, 1, CV_32FC2, (void*)p), {x, y}, false))
}
int vs_mean_masked(const Pic* p, const Pic* mask, double* m) { OK(*m = cv::mean(p->m, mask->m)[0]) }
typedef void (*PutText)(void*, const char*, size_t, const char*);
int vs_qr(const Pic* p, PutText put, void* to) {
    OK(std::vector<std::string> s; cv::QRCodeDetector().detectAndDecodeMulti(p->m, s);
       for (auto& t : s) put(to, t.data(), t.size(), "QRCODE"))
}
int vs_barcode(const Pic* p, PutText put, void* to) {
    OK(std::vector<std::string> s; std::vector<std::string> k; cv::barcode::BarcodeDetector().detectAndDecodeWithType(p->m, s, k);
       for (size_t i = 0; i < s.size(); i++) put(to, s[i].data(), s[i].size(), i < k.size() ? k[i].c_str() : ""))
}
// The networks belong to the thread that made them: they are not safe to share.
int vs_wechat(const Pic* p, const char* det, const char* sr, PutText put, void* to) {
    static thread_local cv::Ptr<cv::wechat_qrcode::WeChatQRCode> q;
    OK(if (!q) q = cv::makePtr<cv::wechat_qrcode::WeChatQRCode>(std::string(det), std::string(sr));
       for (auto& t : q->detectAndDecode(p->m)) put(to, t.data(), t.size(), "QRCODE"))
}
Pic* vs_upsample(const Pic* p, const char* model, int scale) {
    static thread_local cv::Ptr<cv::dnn_superres::DnnSuperResImpl> s;
    PIC(if (!s) { auto n = cv::dnn_superres::DnnSuperResImpl::create(); n->readModel(model); n->setModel("espcn", scale); s = n; }
        s->upsample(p->m, out))
}
// an ordinary camera; null when it does not open
cv::VideoCapture* vs_cap_open(int index, int api) {
    TRY({
        auto c = std::make_unique<cv::VideoCapture>(index, api);
        c->set(cv::CAP_PROP_BUFFERSIZE, 1);
        return c->isOpened() ? c.release() : nullptr;
    })
}
Pic* vs_cap_read(cv::VideoCapture* c) { PIC(if (!c->read(out) || out.empty()) { g_err = "no frame"; return nullptr; }) }
void vs_cap_free(cv::VideoCapture* c) { delete c; }
}
