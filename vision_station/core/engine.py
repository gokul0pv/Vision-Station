"""Project = one model/variant you inspect. It owns a reference image, a scale,
and an ordered list of tools. Load it once at startup and run it thousands of
times — loading per inspection is the classic mistake that kills cycle time."""

import copy
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from vision_station.core import atomic, imio
from vision_station.tools import make_tool, ToolResult

from vision_station import paths

PROJECT_ROOT = paths.PROJECTS

# Steps that prepare an image or a scale and always report "pass": they look
# at nothing on the part. A recipe made of these alone must not pass parts.
NOT_CHECKS = {"image_process", "affine_transform", "polar_unwrap", "image_combine",
              "construct", "calibrate_scale", "calibrate_npoint"}

# Checks run side by side. A run of consecutive checks of these types --
# each reads the picture and the fixture and changes nothing another check
# reads -- is computed on a thread pool as soon as the loop reaches its first
# one; the loop then takes their results in order, so the verdict, the
# aborts and every drawing are exactly as one after another. On the CPU the
# text models then run in parallel (onnxruntime's Run is thread-safe there):
# uop, 172 checks, 4.1 s -> 1.2 s per picture, 2064/2064 results identical.
# On DirectML the model calls stay one at a time (inference._DML_LOCK), and
# text checks queued for it ran slower (2.2 -> 2.5 s): with the text models
# on the GPU only presence checks run side by side.
# VS_CHECK_THREADS: how many at once; 0 or 1 = one after another.
PARALLEL_TYPES = {"presence", "ocr", "ocv"}
TEXT_TYPES = {"ocr", "ocv"}
CHECK_THREADS = int(os.environ.get("VS_CHECK_THREADS", "8") or 0)
_POOL = None
_POOL_LOCK = threading.Lock()


def _check_pool():
    global _POOL
    if CHECK_THREADS <= 1:
        return None
    with _POOL_LOCK:
        if _POOL is None:
            from concurrent.futures import ThreadPoolExecutor
            _POOL = ThreadPoolExecutor(max_workers=CHECK_THREADS, thread_name_prefix="check")
        return _POOL


def _text_on_cpu():
    """The text models run on the CPU (where calls can overlap)."""
    try:
        from vision_station.tools import ocr_engine
        dev = ocr_engine._STATE.get("device") or ocr_engine._device()
        return str(dev).upper() == "CPU"
    except Exception:
        return False


def _parallel_ok(tool, geo_types, text_ok=True):
    """A check that may be computed ahead, beside its neighbours."""
    p = tool.p
    if tool.type_name in TEXT_TYPES and not text_ok:
        return False
    return (tool.enabled and tool.type_name in PARALLEL_TYPES
            and (p.get("capture") or "default") == "default" and "default" not in geo_types
            and (p.get("fixture") or "auto") == "auto" and not p.get("links"))


def _compute(tool, frame, ctx):
    """A check's own result, as the loop computes it: (result, exception)."""
    try:
        return tool.correct_graphics(tool.run(frame, ctx), ctx), None
    except Exception as e:
        return None, e


@dataclass
class Context:
    reference: Optional[np.ndarray] = None
    fixture: Optional[np.ndarray] = None          # 3x3 reference -> current
    mm_per_px: float = 0.0
    folder: str = ""
    share: Dict[str, Any] = field(default_factory=dict)
    # Images produced by image-processing tools, by tool id. Any later tool can
    # read one by naming that id as the image it reads.
    images: Dict[str, Any] = field(default_factory=dict)
    # Diagnostic records, by tool id then record name -- a caliper's projection
    # profile, a histogram, a blob mask. Only collected when asked for: a
    # production run should not spend time drawing plots nobody looks at.
    records: Dict[str, Any] = field(default_factory=dict)
    want_records: bool = False
    # results of the tools that have run so far this inspection, by id
    results: Dict[str, Any] = field(default_factory=dict)
    # Images whose coordinates differ from the camera's -- an affine-resampled
    # region, an unwrapped ring -- and the reference transformed the same way,
    # by the id of the tool that made them.
    ref_images: Dict[str, Any] = field(default_factory=dict)
    # the job's tool objects by id, for tools that must re-run others (a
    # fixture from points finds its features on the reference once)
    tools: Dict[str, Any] = field(default_factory=dict)


def filter_graphics(graphics, opt):
    """A tool's Graphics settings -- VisionPro's Graphics tab -- applied once,
    here, so the run view, the editors, the results queue and exported job
    files all show the same thing. opt: {"region", "results", "labels",
    "search"}, each True unless switched off."""
    out = []
    for g in graphics:
        if g.role == "region":
            show = opt.get("region", True)
        elif g.status == "search":
            show = opt.get("search", True)
        else:
            show = opt.get("results", True)
        if not show:
            continue
        if not opt.get("labels", True):
            g.label = ""
        out.append(g)
    return out


def _outline_and_caption(tool, r, ctx, reads_transformed=False):
    """Every check drawn the same way on every picture: its outline in the
    shape it was drawn, in its result's colour, and its result in words
    (core/annotate.py). Tools that draw their own outline keep it; a check on
    a transformed image is in that image's coordinates and gets no outline
    on the camera's."""
    from vision_station.core import annotate
    if not reads_transformed and not any(g.role == "region" for g in r.graphics):
        try:
            r.graphics = tool.roi_graphic(ctx, r.status) + list(r.graphics)
        except Exception:
            pass
    for g in r.graphics:
        if g.role == "region":
            g.status = r.status
            g.label = ""
    try:
        r.caption = annotate.caption(r, tool.p)
    except Exception:
        r.caption = []


def _local_fixture(H, x, y):
    """The perspective map H (reference -> image) as the affine map that is
    exact at (x, y) and turns and scales as H does there."""
    v = H @ np.array([x, y, 1.0])
    w = v[2]
    u = v[:2] / w
    J = (H[:2, :2] - np.outer(u, H[2, :2])) / w
    A = np.eye(3)
    A[:2, :2] = J
    A[:2, 2] = u - J @ np.array([x, y])
    return A


def _tool_ctx(tool, ctx):
    """The context a check runs in: the run's own, or -- when Align fitted
    the whole board (tools/align.py _board_fit) and this check is under that
    fixture -- a copy whose fixture is the board's map at the check's own
    region. Everything else (results, images, records) is shared."""
    bm = ctx.share.get("board_map") if isinstance(ctx.share, dict) else None
    if bm is None or ctx.fixture is None or ctx.fixture is not bm[0]:
        return ctx
    if tool.type_name == "align" or getattr(tool, "is_fixture", False) or             getattr(tool, "changes_geometry", False):
        return ctx
    r = getattr(tool, "roi", None)
    if r and len(r) == 4:
        cx, cy = r[0] + r[2] / 2.0, r[1] + r[3] / 2.0
    else:
        pts = getattr(tool, "points", None)
        if not pts:
            return ctx
        a = np.asarray(pts, np.float64)
        cx, cy = float(a[:, 0].mean()), float(a[:, 1].mean())
    import copy
    t = copy.copy(ctx)
    t.fixture = _local_fixture(bm[1], cx, cy).astype(np.float32)
    return t


SEAT_NEIGHBOURS = 6        # parts around a part that tell how the board moved there


def _seated_by_neighbours(results, ctx):
    """Part present's 'sits right' shift, judged against the parts around it.

    Align puts the board back with one turn and shift; on a board lying a
    degree turned that is a few pixels off far from the fixture (the fixture
    is small, the board is tall in places, the lens bends the edges). Every
    part there was then found 3-8 px from its place, together, and each one
    failed as lifted -- the whole board NG for nothing. A lifted or pushed
    part moves differently from its neighbours; the board's own error moves
    them all alike. So each part's move is compared with the middle move of
    the SEAT_NEIGHBOURS nearest parts: under the limit it sits right (even
    when all of them sit away from the taught place), over it -- even when
    near its taught place while its neighbours all moved -- it does not."""
    import numpy as np
    from vision_station.core import annotate
    seated = [r for r in results if "seat_move" in (r.values or {})
              and (r.values or {}).get("shift_limit_px")]
    if len(seated) < 4:
        return                               # too few to tell the board's move
    at = np.array([r.values["seat_at"] for r in seated], np.float64)
    mv = np.array([r.values["seat_move"] for r in seated], np.float64)
    k = min(SEAT_NEIGHBOURS, len(seated) - 1)
    for i, r in enumerate(seated):
        v = r.values
        d = np.hypot(*(at - at[i]).T)
        d[i] = np.inf
        near = np.argsort(d)[:k]
        board = np.median(mv[near], axis=0)
        off = float(np.hypot(*(mv[i] - board)))
        limit = float(v["shift_limit_px"])
        v["shift_local_px"] = round(off, 2)
        v["board_move"] = [round(float(board[0]), 2), round(float(board[1]), 2)]
        shift_fail = r.status == "fail" and v.get("shift_over") and \
            r.message.startswith("found ") and "from its place" in r.message
        if shift_fail and off <= limit:
            r.status, r.message = "pass", ""
        elif r.status == "pass" and off > limit:
            r.status = "fail"
            r.message = ("found %.1f px from where the parts around it put it (allowed %.1f) - "
                         "lifted, turned or not on its pads?" % (off, limit))
        else:
            continue
        for g in r.graphics:
            if g.status in ("pass", "fail"):
                g.status = r.status
        tool = (getattr(ctx, "tools", None) or {}).get(r.tool_id)
        try:
            r.caption = annotate.caption(r, tool.p if tool is not None else {})
        except Exception:
            pass


def _resolve_link(ref, by_id):
    """'tool.key' -> that earlier tool's result value; 'tool.score' and
    'tool.status' work too. None when the tool has not run or has no such
    value -- the caller turns that into an error, never a silent default."""
    if not ref or "." not in ref:
        return None
    src, key = ref.split(".", 1)
    r = by_id.get(src)
    if r is None:
        return None
    if key == "score":
        return float(r.score)
    if key == "status":
        return r.status
    v = (r.values or {}).get(key)
    if isinstance(v, (int, float, str, bool)):
        return v
    return None


class Project:
    def __init__(self, folder: str):
        # Absolute, always. Model paths are resolved against the folder at load
        # and some tools resolve them again at run time; with a relative folder
        # the second join doubled the path -- a trained tool opened from a
        # relative location reported "not trained yet" beside its own model.
        self.folder = os.path.abspath(folder)
        self.id = os.path.basename(self.folder.rstrip("/\\"))
        self.path = os.path.join(folder, "project.json")
        self.spec: Dict[str, Any] = {}
        self.reference: Optional[np.ndarray] = None
        self.tools: List = []
        self.load()

    def load(self):
        with open(self.path, "r", encoding="utf-8") as f:
            self.spec = json.load(f)
        ref = self.spec.get("reference_image", "reference.png")
        rp = ref if os.path.isabs(ref) else os.path.join(self.folder, ref)
        self.reference = imio.imread(rp) if os.path.exists(rp) else None
        # Lens calibration, if this model has one. The reference is corrected
        # here, once, because every tool compares the live frame against it:
        # correcting live frames alone would mismatch everywhere, most at the
        # edges where the correction is largest.
        from vision_station.core import calibration
        self.calibration = calibration.load(self.folder)
        if self.calibration is not None and self.reference is not None:
            self.reference = calibration.undistort(self.reference, self.calibration)
        self.tools = self.build_tools()
        # the job's own trained network, when advanced training made one
        # (core/advanced.py): it confirms the part and text checks it learned
        from vision_station.core import advanced
        self.advanced = advanced.load(self.folder, self.spec)
        return self

    def build_tools(self, spec=None):
        """Tool objects for a recipe -- this project's, or a snapshot of it.

        Tools copy their region and settings when they are made, so an edited
        recipe only takes effect once its tools are rebuilt. A front end that
        edits the recipe live must rebuild before each run; one that did not
        kept inspecting with the old region after a drag."""
        out = []
        for t in (spec if spec is not None else self.spec).get("tools", []):
            # deep: a tool writing a linked value into a nested setting must
            # not change the recipe, or the next tool built from it
            t = copy.deepcopy(t)
            p = t.get("params") or {}
            if p.get("model") and not os.path.isabs(p["model"]):
                p["model"] = os.path.join(self.folder, p["model"])
            t["params"] = p
            out.append(make_tool(t))
        return out

    def save(self, spec: Dict[str, Any]):
        atomic.write_json(self.path, spec)     # a power cut never leaves half a recipe
        self.spec = spec
        self.load()

    def set_reference(self, image: np.ndarray):
        if not imio.imwrite(os.path.join(self.folder, "reference.png"), image):
            raise IOError("could not write the reference image in %s" % self.folder)
        self.reference = image

    # -- captures --------------------------------------------------------
    def captures(self) -> List[Dict[str, Any]]:
        """The exposures this model wants per inspection.

        A real switch faceplate needs two. The LEDs clip at any exposure long
        enough to show the panel, and the panel is invisible at any exposure
        short enough to keep the LED colours: measured on one photograph, the
        LED band wanted roughly a twentieth of the exposure the faceplate did.
        One frame cannot serve both, so a model may define several and each
        tool says which it reads.

        A model that defines none behaves exactly as before: a single frame
        called "default".
        """
        caps = self.spec.get("captures") or []
        if not caps:
            return [{"id": "default", "exposure_ms": None, "gain": None}]
        out = []
        for c in caps:
            out.append({"id": c.get("id") or "default",
                        "exposure_ms": c.get("exposure_ms"),
                        "gain": c.get("gain"),
                        "note": c.get("note", "")})
        return out

    # -- the hot path ----------------------------------------------------
    def inspect(self, image, source: str = "api", keep_images: bool = False,
                tools=None, barcode=None, code_rule=None) -> Dict[str, Any]:
        """`image` is either a single frame, or a dict of capture id to frame.

        Passing a single frame keeps every existing recipe working unchanged:
        it is treated as the only capture, and any tool asking for a capture
        that was not supplied falls back to it rather than failing.
        """
        t0 = time.perf_counter()
        several = isinstance(image, dict)
        if several:
            frames = dict(image)
        else:
            frames = {"default": image}
        cal = getattr(self, "calibration", None)
        if cal is not None:
            from vision_station.core import calibration
            frames = {k: calibration.undistort(v, cal) for k, v in frames.items()}
        # `frames.get(...) or ...` raises on a numpy array: truthiness of an
        # array is ambiguous. Same trap that bit the alignment refinement.
        primary = frames.get("default")
        if primary is None:
            primary = next(iter(frames.values()))

        # the job's scale, or the calibration's; following the frame's width
        # when the camera gives another size than the scale was set on
        from vision_station.core import scale as _scale
        mm = _scale.for_frame(self.spec, cal, primary)
        ctx = Context(reference=self.reference, folder=self.folder, mm_per_px=mm,
                      want_records=keep_images)
        if barcode:
            # the code scanned for this part: checks set to compare with it
            # read it from here (Settings > Barcode, tools/text.py)
            ctx.share["barcode"] = str(barcode)
        results: List[ToolResult] = []
        aborted = None
        barcode_ng = None
        part_code = None              # the code the camera read (core/barcode.CODE_KEY)
        missing = set()

        fixtures, by_id = {}, {}
        tool_list = tools if tools is not None else self.tools
        geo_types = {t.id for t in tool_list if getattr(t, "changes_geometry", False)}
        ctx.tools = {t.id: t for t in tool_list}
        pool = _check_pool() if frames.get("default") is not None else None
        ahead = {}                               # tool id -> future, computed ahead
        text_ok = pool is not None and _text_on_cpu()
        for i, tool in enumerate(tool_list):
            if not tool.enabled:
                continue
            want = (tool.p.get("capture") or "default")
            frame = frames.get(want)
            reads_transformed = want in geo_types
            if frame is None and reads_transformed:
                # Never fall back to the camera image here: this tool's region
                # is in the transformed image's coordinates, so the camera image
                # would be inspected in the wrong place without a word.
                r = ToolResult(tool.id, tool.type_name, "error",
                               message="reads the image from %s, which was not produced" % want)
                by_id[tool.id] = r
                ctx.results[tool.id] = r
                results.append(r)
                continue
            if frame is None and want != "default" and (several or want in ctx.tools):
                # The station sent its captures and this one is not among them,
                # or the processed image this tool reads was never made: the
                # check would otherwise run on a different picture and could
                # pass a part it never saw.
                missing.add(want)
                r = ToolResult(tool.id, tool.type_name, "error",
                               message="needs the image %s, which was not produced" % want)
                by_id[tool.id] = r
                ctx.results[tool.id] = r
                results.append(r)
                continue
            if frame is None:
                # Fall back rather than fail: a recipe built on a two-capture
                # station must still run when someone loads a single image from
                # disk to try something out.
                if want != "default":
                    missing.add(want)
                frame = primary
            # Inputs, as VisionPro's terminals. The fixture: 'auto' is whatever
            # the most recent Locate tool set -- the long-standing behaviour --
            # 'none' is image space, or name a Locate tool. And linked settings:
            # a setting driven by an earlier tool's result, read now.
            fx_choice = tool.p.get("fixture") or "auto"
            fx_saved = ctx.fixture
            ref_saved = ctx.reference
            problem = None
            if reads_transformed:
                # the transform already followed the part: no fixture on top,
                # and the reference transformed the same way to compare with
                fx_choice = "none"
                ctx.reference = ctx.ref_images.get(want)
            if fx_choice == "none":
                ctx.fixture = None
            elif fx_choice != "auto":
                if fx_choice not in fixtures:
                    problem = "fixture %s has not run before this tool" % fx_choice
                elif fixtures[fx_choice] is None:
                    problem = "fixture %s did not find the part" % fx_choice
                else:
                    ctx.fixture = fixtures[fx_choice]
            for param, ref in (tool.p.get("links") or {}).items():
                val = _resolve_link(ref, by_id)
                if val is None:
                    problem = "input %s <- %s has no value" % (param, ref)
                    break
                tool.p[param] = val
            if pool is not None and not problem and tool.id not in ahead \
                    and _parallel_ok(tool, geo_types, text_ok):
                # this check and the like ones straight after it: computed
                # side by side now, taken below in their turn
                batch = []
                for t in tool_list[i:]:
                    if not t.enabled:
                        continue
                    if not _parallel_ok(t, geo_types, text_ok):
                        break
                    batch.append(t)
                if len(batch) > 1:
                    if getattr(self, "advanced", None) is not None:
                        # the network's tiles first: alongside the batch they
                        # ran ten times slower
                        from vision_station.core import advanced
                        first = next((t for t in batch if t.id in self.advanced.tools), None)
                        if first is not None:
                            advanced.prefetch(self, first, frame, _tool_ctx(first, ctx))
                    for t in batch:
                        ahead[t.id] = pool.submit(_compute, t, frame, _tool_ctx(t, ctx))
            # the board's own map at this check's place (Align's board fit)
            tctx = _tool_ctx(tool, ctx)
            try:
                if problem:
                    r = ToolResult(tool.id, tool.type_name, "error", message=problem)
                else:
                    fut = ahead.pop(tool.id, None)
                    if fut is not None:
                        r, err = fut.result()
                        if err is not None:
                            raise err
                    else:
                        r = tool.run(frame, tctx)
                        r = tool.correct_graphics(r, tctx)
                    if getattr(self, "advanced", None) is not None:
                        from vision_station.core import advanced
                        r = advanced.apply(self, tool, r, frame, tctx)
                if ctx.images:
                    # a processed image becomes readable by every later tool
                    for k, v in ctx.images.items():
                        frames.setdefault(k, v)
            except Exception as e:
                r = ToolResult(tool.id, tool.type_name, "error", message=f"{type(e).__name__}: {e}")
            _outline_and_caption(tool, r, tctx, reads_transformed)
            gopt = tool.p.get("graphics")
            if gopt:
                r.graphics = filter_graphics(r.graphics, gopt)
            if ctx.want_records and tool.roi is not None and tool.type_name != "align":
                try:
                    patch, _o = tool.crop(frame, tctx)
                    if patch is not None and patch.size:
                        ctx.records.setdefault(tool.id, {}).setdefault(
                            "LastRun.RegionImage", patch.copy())
                except Exception:
                    pass
            if tool.type_name == "align" or getattr(tool, "is_fixture", False):
                fixtures[tool.id] = ctx.fixture if r.status == "pass" else None
            elif fx_choice != "auto":
                ctx.fixture = fx_saved          # a chosen fixture applies to this tool only
            ctx.reference = ref_saved
            by_id[tool.id] = r
            ctx.results[tool.id] = r
            results.append(r)
            # A failed fixture makes every later ROI meaningless. Stop rather
            # than emit a page of bogus failures the operator has to read past.
            if tool.type_name == "align" and r.status != "pass":
                aborted = "alignment failed — remaining tools skipped"
                break
            # The part does not carry the code that was scanned: it is NG
            # whatever else it looks like, and the rest is not inspected.
            if (r.values or {}).get("barcode_match") is False:
                barcode_ng = r.message or "Barcode not good"
                aborted = "Barcode not good — remaining checks skipped"
                break
            # The camera reads the part's code: it must pass the barcode rule
            # (Settings > Barcode) before anything else is inspected.
            if getattr(tool, "p", {}).get("code_from_text") and                     tool.type_name in ("ocr", "code_read"):
                from vision_station.core import barcode as _bc
                v = r.values or {}
                texts = v.get("texts") or v.get("lines") or                     ([v["text"]] if v.get("text") else [])
                if not texts and isinstance(v.get("codes"), list):
                    texts = [c.get("data", "") if isinstance(c, dict) else str(c)
                             for c in v["codes"]]
                code, why = _bc.code_from_texts(texts, code_rule or {})
                if code is None:
                    barcode_ng = "Code not valid: %s" % why
                    aborted = "Code not valid — remaining checks skipped"
                    break
                part_code = code
                ctx.share["barcode"] = code
        # a run stopped early (alignment, barcode) leaves no check still
        # running against this picture once it returns
        for f in ahead.values():
            f.cancel()
        if ahead:
            from concurrent.futures import wait
            wait(list(ahead.values()))

        from vision_station.tools import count as _count
        _count.release_pictures()            # example pictures: decoded once per run
        if not aborted:
            _seated_by_neighbours(results, ctx)
        crit_fail = [r for r in results
                     if r.status in ("fail", "error")
                     and next((t.critical for t in self.tools if t.id == r.tool_id), True)]
        noncrit = [r for r in results if r.status in ("fail", "error") and r not in crit_fail]
        verdict = "FAIL" if crit_fail else ("WARN" if noncrit else "PASS")
        if not any(t.enabled and t.type_name not in NOT_CHECKS for t in tool_list):
            # A recipe with no checks, every check switched off, or only image
            # preparation steps looked at nothing: it must not pass every part
            # that comes along.
            verdict = "FAIL"
            aborted = aborted or "no active checks in this job"
        if barcode_ng:
            verdict = "FAIL"                     # even from a check marked not critical

        return {
            "id": uuid.uuid4().hex[:12],
            "project": self.id,
            "verdict": verdict,
            "source": source,
            "captures_used": sorted(frames),
            "captures_missing": sorted(missing),
            # Processed images, for record displays. Opt-in: a production run
            # does not need to carry full-resolution copies of every filter.
            "images": dict(ctx.images) if keep_images else {},
            "records": dict(ctx.records) if keep_images else {},
            "input_image": primary if keep_images else None,
            "timestamp": time.time(),
            "total_ms": round((time.perf_counter() - t0) * 1000, 2),
            "image_size": [int(primary.shape[1]), int(primary.shape[0])],
            "aborted": aborted,
            "barcode_ng": barcode_ng,
            "code": part_code,
            "failed_tools": [r.tool_id for r in crit_fail],
            "tools": [r.to_dict() for r in results],
        }


class ProjectStore:
    def __init__(self, root: str = PROJECT_ROOT):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self.cache: Dict[str, Project] = {}

    def _folder(self, pid: str) -> str:
        """A plain project is 'name'; a side of a job is 'job/side', which lives
        at <job>/sides/<side>. Each side is a complete project, so everything
        that opens a project opens a side."""
        if "/" in pid:
            job, side = pid.split("/", 1)
            return os.path.join(self.root, job, "sides", side)
        return os.path.join(self.root, pid)

    def list(self) -> List[Dict[str, Any]]:
        out = []
        for name in sorted(os.listdir(self.root)):
            d = os.path.join(self.root, name)
            jp = os.path.join(d, "job.json")
            if os.path.exists(jp):
                try:
                    with open(jp, "r", encoding="utf-8") as f:
                        job = json.load(f)
                except Exception as e:
                    out.append({"id": name, "name": name, "error": str(e)})
                    continue
                for meta in job.get("sides", []):
                    sid = "%s/%s" % (name, meta["id"])
                    if not os.path.exists(os.path.join(self._folder(sid), "project.json")):
                        continue
                    out.append({"id": sid, "name": meta.get("name", meta["id"]),
                                "job": name, "job_name": job.get("name", name),
                                "side": meta["id"]})
                continue
            if os.path.exists(os.path.join(d, "project.json")):
                try:
                    p = self.get(name)
                    out.append({"id": name, "name": p.spec.get("name", name),
                                "tools": len(p.tools),
                                "has_reference": p.reference is not None})
                except Exception as e:
                    out.append({"id": name, "name": name, "error": str(e)})
        return out

    def get(self, pid: str) -> Project:
        if pid not in self.cache:
            d = self._folder(pid)
            if not os.path.exists(os.path.join(d, "project.json")):
                raise FileNotFoundError(f"no project '{pid}'")
            self.cache[pid] = Project(d)
        return self.cache[pid]

    def create(self, pid: str, name: str) -> Project:
        d = os.path.join(self.root, pid)
        os.makedirs(d, exist_ok=True)
        atomic.write_json(os.path.join(d, "project.json"),
                          {"name": name, "reference_image": "reference.png",
                           "mm_per_px": 0.0, "tools": []})
        self.cache.pop(pid, None)
        return self.get(pid)

    def reload(self, pid: str) -> Project:
        self.cache.pop(pid, None)
        return self.get(pid)
