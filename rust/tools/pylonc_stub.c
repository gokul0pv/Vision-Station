/* A stand-in for Basler's PylonC library, to test crates/vs-camera/src/pylonc.rs
   without a camera. It is compiled against Basler's OWN headers (not kept here:
   tools/pylonc_stub.sh), so every signature, constant and structure is theirs.
   It ends the program when functions are called in an order Basler's sample
   OverlappedGrab.c does not allow. Two cameras: a listed USB one, and a GigE one
   that is found only after PylonGigEAnnounceRemoteDevice("10.0.0.5"). */
#include <pylonc/PylonC.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MUST(c) do { if (!(c)) { fprintf(stderr, "pylonc_stub %s:%d: not allowed: %s\n", __func__, __LINE__, #c); abort(); } } while (0)
#define FAIL(t) do { snprintf(detail, sizeof detail, "%s", t); return GENAPI_E_FAIL; } while (0)
#define API GENAPIC_RESULT PYLONC_CC
#define ON(h) struct Dev* d = (struct Dev*)(h); MUST(d && d->magic == 77)
enum { W = 8, H = 4, PAD = 4, MAXB = 32 };

struct Node { const char* name; EGenApiNodeType kind; int64_t i, lo, hi, inc; double f, flo, fhi; char s[32]; const char* const* opts; int ro; };
struct Buf { void* p; size_t n; int registered, queued; const void* ctx; };
struct Dev {
    int magic, which, gone, open, stream, prepared, streaming, running; size_t max_n, max_size;
    struct Node nodes[32]; int count; struct Node tl[1], sg[1];
    struct Buf b[MAXB]; int in[MAXB], nin, out[MAXB], nout, status[MAXB], shot[MAXB], frames;
    PylonDeviceRemCb_t* removed;
};
struct Conv { int magic; EPylonPixelType out; struct Node n[1]; };
static _Thread_local char detail[4096];
static _Atomic int announced, inited, live, probed, busy;
static const char* const AUTO[] = {"Off", "Once", "Continuous", 0};
static const char* const ONOFF[] = {"Off", "On", 0};
static const char* const SEL[] = {"AcquisitionStart", "FrameStart", 0};
static const char* const PF[] = {"Mono8", "YUV422Packed", "BayerRG8", "Hidden", 0};
static const char* const MODE[] = {"SingleFrame", "Continuous", 0};
static const char* const ALIGN[] = {"LsbAligned", "MsbAligned", 0};
static struct Node entries[4096]; static _Atomic unsigned nentries;

static void put(void* b, size_t* n, const char* t, GENAPIC_RESULT* r) {
    size_t need = strlen(t) + 1;
    *r = GENAPI_E_OK;
    if (!b) { *n = need; return; }
    if (*n < need) { *n = need; *r = GENAPI_E_INSUFFICIENT_BUFFER; return; }
    memcpy(b, t, need); *n = need;
}
#define PUT(b, n, t) do { GENAPIC_RESULT r_; put(b, n, t, &r_); return r_; } while (0)
API GenApiGetLastErrorMessage(char* b, size_t* n) { PUT(b, n, "Unspecified error occurred."); }
API GenApiGetLastErrorDetail(char* b, size_t* n) { PUT(b, n, detail); }
API PylonInitialize(void) { inited++; return 0; }

API PylonEnumerateDevices(size_t* n) { MUST(inited); *n = 1 + announced; return 0; }
API PylonGigEAnnounceRemoteDevice(const char* ip) { if (!strcmp(ip, "10.0.0.9")) FAIL("No route to the device."); if (!strcmp(ip, "10.0.0.5")) announced = 1; return 0; }
API PylonGetDeviceInfoHandle(size_t i, PYLON_DEVICE_INFO_HANDLE* h) { MUST(i < 1u + announced); *h = (PYLON_DEVICE_INFO_HANDLE)(i + 1); return 0; }
API PylonDeviceGetDeviceInfoHandle(PYLON_DEVICE_HANDLE hd, PYLON_DEVICE_INFO_HANDLE* h) { ON(hd); *h = (PYLON_DEVICE_INFO_HANDLE)(size_t)(d->which + 1); return 0; }
API PylonDeviceInfoGetPropertyValueByName(PYLON_DEVICE_INFO_HANDLE h, const char* k, char* b, size_t* n) {
    static const char* const V[][3] = {{PYLON_DEVINFO_VENDOR_NAME_KEY, "Basler", "Basler"}, {PYLON_DEVINFO_MODEL_NAME_KEY, "stub-usb", "stub-gige"},
        {PYLON_DEVINFO_SERIAL_NUMBER_KEY, "111", "222"}, {PYLON_DEVINFO_DEVICE_CLASS_KEY, "BaslerUsb", "BaslerGigE"},
        {PYLON_DEVINFO_USER_DEFINED_NAME_KEY, "", "side"}, {PYLON_DEVINFO_IP_ADDRESS_KEY, 0, "10.0.0.5"}};
    for (int i = 0; i < 6; i++) if (!strcmp(V[i][0], k) && V[i][(size_t)h]) PUT(b, n, V[i][(size_t)h]);
    FAIL("no such property");
}
static void add(struct Dev* d, struct Node n) { d->nodes[d->count++] = n; }
API PylonCreateDeviceByIndex(size_t i, PYLON_DEVICE_HANDLE* h) {
    MUST(i < 1u + announced);
    struct Dev* d = calloc(1, sizeof *d);
    d->magic = 77; d->which = (int)i; live++;
    add(d, (struct Node){.name = i ? "ExposureTimeAbs" : "ExposureTime", .kind = FloatNode, .f = 5000, .flo = 35, .fhi = 1e6});
    add(d, (struct Node){.name = "GainRaw", .kind = IntegerNode, .hi = 512, .inc = 1});
    add(d, (struct Node){.name = "Width", .kind = IntegerNode, .i = W, .lo = 2, .hi = 64, .inc = 2});
    add(d, (struct Node){.name = "WidthMax", .kind = IntegerNode, .i = 64, .hi = 64, .inc = 1, .ro = 1});
    add(d, (struct Node){.name = "ReverseX", .kind = BooleanNode});
    add(d, (struct Node){.name = "PixelFormat", .kind = EnumerationNode, .s = "YUV422Packed", .opts = PF});
    add(d, (struct Node){.name = "ExposureAuto", .kind = EnumerationNode, .s = "Once", .opts = AUTO});
    add(d, (struct Node){.name = "TriggerSelector", .kind = EnumerationNode, .s = "FrameStart", .opts = SEL});
    add(d, (struct Node){.name = "TriggerMode", .kind = EnumerationNode, .s = "On", .opts = ONOFF});
    add(d, (struct Node){.name = "AcquisitionMode", .kind = EnumerationNode, .s = "SingleFrame", .opts = MODE});
    add(d, (struct Node){.name = "AcquisitionStart", .kind = CommandNode});
    /* what the test wants to happen */
    add(d, (struct Node){.name = "StubNext", .kind = IntegerNode, .i = 1, .lo = -9, .hi = 99, .inc = 1});
    d->tl[0] = (struct Node){.name = "HeartbeatTimeout", .kind = IntegerNode, .i = 3000, .lo = 500, .hi = 600000, .inc = 1};
    d->sg[0] = (struct Node){.name = "ProbePacketSize", .kind = CommandNode};
    *h = (PYLON_DEVICE_HANDLE)d;
    return 0;
}
API PylonDestroyDevice(PYLON_DEVICE_HANDLE h) { ON(h); MUST(!d->open); d->magic = 0; live--; free(d); return 0; }
API PylonDeviceOpen(PYLON_DEVICE_HANDLE h, int mode) {
    ON(h); MUST(!d->open && mode == (PYLONC_ACCESS_MODE_CONTROL | PYLONC_ACCESS_MODE_STREAM));
    if (busy) FAIL("The device is controlled by another application.\nErr: (0xE1018006)");
    d->open = 1; return 0;
}
API PylonDeviceClose(PYLON_DEVICE_HANDLE h) { ON(h); MUST(d->open && !d->stream && !d->removed); d->open = 0; return 0; }
/* a node map is a tagged pointer to the device: 0 camera, 1 transport, 2 stream; or a converter */
struct MapRef { struct Node* n; int* count; int one; };
static struct MapRef maps[4096]; static _Atomic unsigned nmaps;
static NODEMAP_HANDLE map(struct Node* n, int* count) { struct MapRef* m = &maps[nmaps++ % 4096]; *m = (struct MapRef){n, count, 1}; return (NODEMAP_HANDLE)m; }
API PylonDeviceGetNodeMap(PYLON_DEVICE_HANDLE h, NODEMAP_HANDLE* m) { ON(h); MUST(d->open); *m = map(d->nodes, &d->count); return 0; }
API PylonDeviceGetTLNodeMap(PYLON_DEVICE_HANDLE h, NODEMAP_HANDLE* m) { ON(h); MUST(d->open); *m = map(d->tl, 0); return 0; }
API PylonDeviceRegisterRemovalCallback(PYLON_DEVICE_HANDLE h, PylonDeviceRemCb_t* f, PYLON_DEVICECALLBACK_HANDLE* c) { ON(h); d->removed = f; *c = (PYLON_DEVICECALLBACK_HANDLE)d; return 0; }
API PylonDeviceDeregisterRemovalCallback(PYLON_DEVICE_HANDLE h, PYLON_DEVICECALLBACK_HANDLE c) { ON(h); MUST((void*)c == d); d->removed = 0; return 0; }
API PylonDeviceExecuteCommandFeature(PYLON_DEVICE_HANDLE h, const char* k) {
    ON(h);
    if (!strcmp(k, "AcquisitionStart")) { MUST(d->streaming && !d->running); d->running = 1; return 0; }
    MUST(!strcmp(k, "AcquisitionStop")); d->running = 0; if (d->gone) FAIL("The camera device has been physically removed."); return 0;
}

API PylonDeviceGetNumStreamGrabberChannels(PYLON_DEVICE_HANDLE h, size_t* n) { ON(h); *n = 1; return 0; }
API PylonDeviceGetStreamGrabber(PYLON_DEVICE_HANDLE h, size_t i, PYLON_STREAMGRABBER_HANDLE* s) { ON(h); MUST(d->open && i == 0); *s = (PYLON_STREAMGRABBER_HANDLE)d; return 0; }
API PylonStreamGrabberOpen(PYLON_STREAMGRABBER_HANDLE h) { ON(h); MUST(!d->stream); d->stream = 1; return 0; }
API PylonStreamGrabberClose(PYLON_STREAMGRABBER_HANDLE h) { ON(h); MUST(d->stream && !d->prepared); d->stream = 0; return 0; }
API PylonStreamGrabberGetNodeMap(PYLON_STREAMGRABBER_HANDLE h, NODEMAP_HANDLE* m) { ON(h); MUST(d->stream); *m = map(d->sg, 0); return 0; }
API PylonStreamGrabberGetWaitObject(PYLON_STREAMGRABBER_HANDLE h, PYLON_WAITOBJECT_HANDLE* w) { ON(h); MUST(d->stream); *w = (PYLON_WAITOBJECT_HANDLE)d; return 0; }
API PylonStreamGrabberGetPayloadSize(PYLON_DEVICE_HANDLE hd, PYLON_STREAMGRABBER_HANDLE h, size_t* n) { ON(h); MUST((void*)hd == d); *n = (W + PAD) * H; return 0; }
API PylonStreamGrabberSetMaxNumBuffer(PYLON_STREAMGRABBER_HANDLE h, size_t n) { ON(h); MUST(!d->prepared && n <= MAXB); d->max_n = n; return 0; }
API PylonStreamGrabberSetMaxBufferSize(PYLON_STREAMGRABBER_HANDLE h, size_t n) { ON(h); MUST(!d->prepared); d->max_size = n; return 0; }
API PylonStreamGrabberPrepareGrab(PYLON_STREAMGRABBER_HANDLE h) {
    ON(h); MUST(d->stream && !d->prepared && d->max_n && d->max_size);
    d->prepared = 1; d->nin = d->nout = 0; memset(d->b, 0, sizeof d->b); return 0;
}
API PylonStreamGrabberRegisterBuffer(PYLON_STREAMGRABBER_HANDLE h, void* p, size_t n, PYLON_STREAMBUFFER_HANDLE* b) {
    ON(h); MUST(d->prepared && !d->streaming && n <= d->max_size);
    for (size_t i = 0; i < d->max_n; i++) if (!d->b[i].registered) { d->b[i] = (struct Buf){p, n, 1, 0, 0}; *b = (PYLON_STREAMBUFFER_HANDLE)(i + 1); return 0; }
    MUST(!"more buffers than SetMaxNumBuffer said"); return 0;
}
API PylonStreamGrabberDeregisterBuffer(PYLON_STREAMGRABBER_HANDLE h, PYLON_STREAMBUFFER_HANDLE b) {
    ON(h); struct Buf* x = &d->b[(size_t)b - 1]; MUST(!d->streaming && x->registered && !x->queued); x->registered = 0; return 0;
}
API PylonStreamGrabberQueueBuffer(PYLON_STREAMGRABBER_HANDLE h, PYLON_STREAMBUFFER_HANDLE b, const void* ctx) {
    ON(h); int i = (int)((size_t)b - 1); MUST(d->b[i].registered && !d->b[i].queued);
    d->b[i].queued = 1; d->b[i].ctx = ctx; d->in[d->nin++] = i; return 0;
}
API PylonStreamGrabberStartStreamingIfMandatory(PYLON_STREAMGRABBER_HANDLE h) { ON(h); MUST(d->prepared && d->nin); d->streaming = 1; return 0; }
API PylonStreamGrabberStopStreamingIfMandatory(PYLON_STREAMGRABBER_HANDLE h) { ON(h); MUST(!d->running); d->streaming = 0; return 0; }
static void fill(struct Dev* d, int status) {
    if (!d->nin) return;                         /* no buffer free: the frame is lost */
    int i = d->in[0]; memmove(d->in, d->in + 1, --d->nin * sizeof(int));
    d->frames++; d->shot[i] = d->frames; d->status[i] = status; d->out[d->nout++] = i;
    if (status == Grabbed) for (int y = 0; y < H; y++) for (int x = 0; x < W + PAD; x++) ((unsigned char*)d->b[i].p)[y * (W + PAD) + x] = x < W ? (unsigned char)(d->frames * 10 + y * W + x) : 255;
}
API PylonStreamGrabberFlushBuffersToOutput(PYLON_STREAMGRABBER_HANDLE h) { ON(h); while (d->nin) fill(d, Canceled); return 0; }
API PylonStreamGrabberFinishGrab(PYLON_STREAMGRABBER_HANDLE h) {
    ON(h); MUST(d->prepared && !d->streaming); for (int i = 0; i < MAXB; i++) MUST(!d->b[i].registered); d->prepared = 0; return 0;
}
API PylonStreamGrabberRetrieveResult(PYLON_STREAMGRABBER_HANDLE h, PylonGrabResult_t* r, _Bool* ready) {
    ON(h); MUST(d->prepared); *ready = d->nout > 0;
    if (!d->nout) return 0;
    int i = d->out[0]; memmove(d->out, d->out + 1, --d->nout * sizeof(int));
    memset(r, 0, sizeof *r); d->b[i].queued = 0;
    r->Context = d->b[i].ctx; r->hBuffer = (PYLON_STREAMBUFFER_HANDLE)(size_t)(i + 1); r->pBuffer = d->b[i].p; r->Status = d->status[i];
    r->PayloadType = PayloadType_Image; r->PixelType = PixelType_BayerRG8; r->TimeStamp = 0x1122334455667788ull; r->SizeX = W; r->SizeY = H; r->OffsetX = -1; r->OffsetY = -2;
    r->PaddingX = PAD; r->PaddingY = -3; r->PayloadSize = (W + PAD) * H; r->ErrorCode = d->status[i] == Failed ? 0xE1000014u : 0; r->BlockID = d->shot[i];
    return 0;
}
static void* tell(void* d) { ((struct Dev*)d)->removed((PYLON_DEVICE_HANDLE)d); return 0; }
/* StubNext: n frames came by now; 0: none comes; -1: a broken one; -2: unplugged; -3: an error */
API PylonWaitObjectWait(PYLON_WAITOBJECT_HANDLE h, uint32_t ms, _Bool* ready) {
    ON(h); MUST(d->prepared && ms <= 500);
    int64_t want = 1;
    for (int i = 0; i < d->count; i++) if (!strcmp(d->nodes[i].name, "StubNext")) { want = d->nodes[i].i; d->nodes[i].i = want ? 1 : 0; }
    if (want == -3) FAIL("wait failed");
    if (d->gone) FAIL("The camera device has been physically removed.");
    if (want == -2) {                            /* told on another thread, as Pylon does */
        pthread_t t; d->gone = 1; MUST(d->removed); pthread_create(&t, 0, tell, d); pthread_join(t, 0); *ready = 0; return 0;
    }
    if (want == -1) fill(d, Failed);
    for (; want > 0 && d->running; want--) fill(d, Grabbed);
    *ready = d->nout > 0; return 0;
}

static struct Node* N(NODE_HANDLE h) { MUST(h); return (struct Node*)h; }
API GenApiNodeMapGetNode(NODEMAP_HANDLE m, const char* k, NODE_HANDLE* h) {
    struct MapRef* r = (struct MapRef*)m; int n = r->count ? *r->count : r->one;
    for (int i = 0; i < n; i++) if (!strcmp(r->n[i].name, k)) { *h = (NODE_HANDLE)&r->n[i]; return 0; }
    *h = GENAPIC_INVALID_HANDLE; return 0;
}
API GenApiNodeGetType(NODE_HANDLE h, EGenApiNodeType* t) { *t = N(h)->kind; return 0; }
API GenApiNodeIsReadable(NODE_HANDLE h, _Bool* r) { *r = N(h)->kind != CommandNode; return 0; }
API GenApiNodeIsWritable(NODE_HANDLE h, _Bool* r) { *r = !N(h)->ro; return 0; }
API GenApiNodeIsAvailable(NODE_HANDLE h, _Bool* r) { *r = strcmp(N(h)->s, "Hidden") != 0; return 0; }
API GenApiNodeToString(NODE_HANDLE h, char* b, size_t* n) { MUST(N(h)->kind == EnumerationNode); PUT(b, n, N(h)->s); }
API GenApiNodeFromString(NODE_HANDLE h, const char* t) {
    struct Node* n = N(h); MUST(n->kind == EnumerationNode);
    for (int i = 0; n->opts[i]; i++) if (!strcmp(n->opts[i], t)) { snprintf(n->s, sizeof n->s, "%s", t); return 0; }
    FAIL("cannot convert value, the value is invalid.");
}
#define IS(k) struct Node* n = N(h); MUST(n->kind == k)
API GenApiIntegerSetValue(NODE_HANDLE h, int64_t v) { IS(IntegerNode); if (v < n->lo || v > n->hi) FAIL("Value must be within the limits."); if ((v - n->lo) % n->inc) FAIL("Value is not on a step."); n->i = v; return 0; }
API GenApiIntegerGetValue(NODE_HANDLE h, int64_t* v) { IS(IntegerNode); *v = n->i; return 0; }
API GenApiIntegerGetMin(NODE_HANDLE h, int64_t* v) { IS(IntegerNode); *v = n->lo; return 0; }
API GenApiIntegerGetMax(NODE_HANDLE h, int64_t* v) { IS(IntegerNode); *v = n->hi; return 0; }
API GenApiIntegerGetInc(NODE_HANDLE h, int64_t* v) { IS(IntegerNode); *v = n->inc; return 0; }
API GenApiBooleanSetValue(NODE_HANDLE h, _Bool v) { IS(BooleanNode); n->i = v; return 0; }
API GenApiBooleanGetValue(NODE_HANDLE h, _Bool* v) { IS(BooleanNode); *v = n->i != 0; return 0; }
API GenApiFloatSetValue(NODE_HANDLE h, double v) { IS(FloatNode); n->f = v; return 0; }
API GenApiFloatGetValue(NODE_HANDLE h, double* v) { IS(FloatNode); *v = n->f; return 0; }
API GenApiFloatGetMin(NODE_HANDLE h, double* v) { IS(FloatNode); *v = n->flo; return 0; }
API GenApiFloatGetMax(NODE_HANDLE h, double* v) { IS(FloatNode); *v = n->fhi; return 0; }
API GenApiCommandExecute(NODE_HANDLE h) { IS(CommandNode); if (!strcmp(n->name, "ProbePacketSize")) probed++; return 0; }
API GenApiEnumerationGetNumEntries(NODE_HANDLE h, size_t* c) { IS(EnumerationNode); for (*c = 0; n->opts[*c]; ++*c); return 0; }
API GenApiEnumerationGetEntryByIndex(NODE_HANDLE h, size_t i, NODE_HANDLE* e) {
    IS(EnumerationNode); struct Node* x = &entries[nentries++ % 4096]; *x = (struct Node){.name = "entry", .kind = EnumEntryNode};
    snprintf(x->s, sizeof x->s, "%s", n->opts[i]); *e = (NODE_HANDLE)x; return 0;
}
API GenApiEnumerationEntryGetSymbolic(NODE_HANDLE h, char* b, size_t* l) { IS(EnumEntryNode); PUT(b, l, n->s); }

API PylonImageFormatConverterCreate(PYLON_IMAGE_FORMAT_CONVERTER_HANDLE* h) {
    struct Conv* c = calloc(1, sizeof *c); c->magic = 88; live++;
    c->n[0] = (struct Node){.name = "OutputBitAlignment", .kind = EnumerationNode, .s = "LsbAligned", .opts = ALIGN};
    *h = (PYLON_IMAGE_FORMAT_CONVERTER_HANDLE)c; return 0;
}
API PylonImageFormatConverterDestroy(PYLON_IMAGE_FORMAT_CONVERTER_HANDLE h) { struct Conv* c = (struct Conv*)h; MUST(c->magic == 88); live--; free(c); return 0; }
API PylonImageFormatConverterGetNodeMap(PYLON_IMAGE_FORMAT_CONVERTER_HANDLE h, NODEMAP_HANDLE* m) { *m = map(((struct Conv*)h)->n, 0); return 0; }
API PylonImageFormatConverterSetOutputPixelFormat(PYLON_IMAGE_FORMAT_CONVERTER_HANDLE h, EPylonPixelType t) { ((struct Conv*)h)->out = t; return 0; }
API PylonImageFormatConverterConvert(PYLON_IMAGE_FORMAT_CONVERTER_HANDLE h, void* to, size_t nto, const void* from, size_t nfrom, EPylonPixelType t, uint32_t w, uint32_t hh, size_t pad, EPylonImageOrientation o) {
    struct Conv* c = (struct Conv*)h;
    MUST(c->magic == 88 && c->out == PixelType_BGR8packed && !strcmp(c->n[0].s, "MsbAligned") && t == PixelType_BayerRG8 && o == ImageOrientation_TopDown);
    MUST(w == W && hh == H && pad == PAD && nfrom == (W + PAD) * H && nto == W * H * 3);
    for (uint32_t y = 0; y < hh; y++) for (uint32_t x = 0; x < w; x++) for (int k = 0; k < 3; k++) ((unsigned char*)to)[(y * w + x) * 3 + k] = ((const unsigned char*)from)[y * (w + pad) + x] + k;
    return 0;
}
/* for the test: devices and converters not given back */
int pylonc_stub_live(void) { return live; }
/* how often the packet size was tried */
int pylonc_stub_probed(void) { return probed; }
/* another program has the cameras */
void pylonc_stub_busy(int yes) { busy = yes; }
