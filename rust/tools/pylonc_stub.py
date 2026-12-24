"""Checks crates/vs-camera/src/pylonc.rs against Basler's own headers: every
function's parameters, the constants and the layout of the grab result, as
Microsoft's compiler and this Mac's lay them out. Called by pylonc_stub.sh.

    python3 tools/pylonc_stub.py <folder with pylonc/PylonC.h and genapic/GenApiC.h>"""
import os
import re
import subprocess
import sys
import tempfile

INC = sys.argv[1]
RS = open(os.path.join(os.path.dirname(__file__), "../crates/vs-camera/src/pylonc.rs")).read()
WIN = "x86_64-pc-windows-msvc"
# Rust's constant -> Basler's
NAMES = {"CONTROL_AND_STREAM": "PYLONC_ACCESS_MODE_CONTROL | PYLONC_ACCESS_MODE_STREAM", "BGR8PACKED": "PixelType_BGR8packed",
         "TOP_DOWN": "ImageOrientation_TopDown", "GRABBED": "Grabbed", "INTEGER": "IntegerNode", "BOOLEAN": "BooleanNode",
         "FLOAT": "FloatNode", "STRING": "StringNode", "ENUMERATION": "EnumerationNode"}
# Rust's parameter -> what it may be in C, and its size
HANDLE = r"(NODEMAP|NODE|PYLON_\w+)_HANDLE"
ENUM = r"(EGenApiNodeType|EPylonImageOrientation)"
KINDS = {"H": HANDLE, "*mut H": HANDLE + r" ?\*", "Text": r"const char ?\*", "Buf": r"char ?\*", "*mut usize": r"size_t ?\*", "usize": "size_t",
         "*mut u8": r"_Bool ?\*", "bool": "_Bool", "u32": "uint32_t", "i64": "int64_t", "*mut i64": r"int64_t ?\*", "f64": "double",
         "*mut f64": r"double ?\*", "c_int": rf"(int|{ENUM})", "*mut c_int": rf"{ENUM} ?\*", "PixelType": "EPylonPixelType",
         "*const c_void": r"const void ?\*", "*mut c_void": r"void ?\*", "*mut GrabResult": r"PylonGrabResult_t ?\*",
         "RemovalCallback": r"PylonDeviceRemCb_t ?\*"}
bad = []


def split(t):
    return [x.strip() for x in t.split(",") if x.strip()]


headers = "".join(open(os.path.join(INC, p), encoding="latin1").read() for p in ("pylonc/PylonC.h", "genapic/GenApiC.h"))
headers = re.sub(r"/\*.*?\*/|//[^\n]*", " ", headers, flags=re.S)
headers = re.sub(r"\b(PINVOKE\w*|RETVAL_PAR|STRING_PAR|OUT_PAR|IN_PAR)\b", " ", headers)  # words older ones have for other languages
headers = re.sub(r"\s*\*\s*", "* ", headers)
# a function may stand there twice, for old names: the one with the calling convention counts
found = {m[1]: m[2] for m in re.finditer(r"GENAPIC_RESULT\s+(?:PYLONC_CC|GENAPIC_CC)\s+(\w+)\s*\(([^)]*)\)", headers)}
mine = re.findall(r"^ {4}(\w+)\(([^)]*)\);$", RS[RS.index("api! {"):], re.M)
for name, args in mine:
    if name not in found:
        bad.append(f"{name}: not in Basler's headers, or not with their calling convention")
        continue
    theirs = [re.sub(r"\s+", " ", re.sub(r"\bstruct\b", "", a)).strip() for a in split(found[name]) if a != "void"]
    ours = split(args)
    ok = len(theirs) == len(ours) and all(re.fullmatch(KINDS[o] + r" ?\w+", t) for o, t in zip(ours, theirs))
    if not ok:
        bad.append(f"{name}: {ours} against {theirs}")

fields = re.findall(r"^    (\w+): ([^,]+),$", re.search(r"struct GrabResult \{(.*?)\n\}", RS, re.S)[1], re.M)
types = {"*const c_void": "void*", "H": "void*", "c_int": "int", "u64": "uint64_t", "u32": "uint32_t"}
consts = dict(re.findall(r"^const (\w+): (?:c_int|PixelType) = ([^;]+);", RS, re.M))
if set(consts) != set(NAMES):
    bad.append(f"constants: {set(consts) ^ set(NAMES)}")
theirs = re.search(r"typedef struct\s*\w*\s*\{([^}]*)\}\s*PylonGrabResult_t", headers)
theirs = re.findall(r"(\w+)\s*;", theirs[1])
flat = lambda t: t.lower().replace("_", "")
if [flat(f) for f, _ in fields] != [re.sub("^[hp](?=buffer)", "", flat(t)) if flat(t) != "pbuffer" else "data" for t in theirs]:
    bad.append(f"grab result: {fields} against {theirs}")
c = "#include <pylonc/PylonC.h>\n#include <stddef.h>\ntypedef struct {"
for win in (True, False):
    body = "".join(f"{types.get(t, 'int' if win else 'long')} f{i};" for i, (_, t) in enumerate(fields))
    c += ("\n#ifdef _WIN32\n" if win else "\n#else\n") + body
c += "\n#endif\n} Mine;\n_Static_assert(sizeof(Mine) == sizeof(PylonGrabResult_t), \"size of the grab result\");\n"
for i, t in enumerate(theirs):
    c += f'_Static_assert(offsetof(Mine, f{i}) == offsetof(PylonGrabResult_t, {t}) && sizeof(((Mine*)0)->f{i}) == sizeof(((PylonGrabResult_t*)0)->{t}), "{t}");\n'
c += "#ifdef _WIN32\n_Static_assert(sizeof(EPylonPixelType) == 4, \"pixel type\");\n#else\n_Static_assert(sizeof(EPylonPixelType) == 8, \"pixel type\");\n#endif\n"
for k, v in consts.items():
    c += f'_Static_assert(({v.replace("_", "")}) == ({NAMES[k]}), "{k}");\n'
c += '_Static_assert(sizeof(GENAPIC_RESULT) == sizeof(long) && sizeof(_Bool) == 1 && GENAPI_E_OK == 0, "result");\n'
with tempfile.TemporaryDirectory() as d:
    open(d + "/check.c", "w").write(c)
    # enough of Windows' headers for Basler's to be read
    os.mkdir(d + "/win")
    open(d + "/win/windows.h", "w").write("#pragma once\ntypedef long HRESULT;\ntypedef void* HANDLE;\ntypedef HANDLE* PHANDLE;\ntypedef void* HWND;\ntypedef unsigned long DWORD;\ntypedef int BOOL;\n"
                                          "#define S_OK 0\n")
    open(d + "/win/stdio.h", "w").write("#pragma once\n#define FILENAME_MAX 260\ntypedef struct F FILE;\n")
    for m in ("genapic/GenApiCModule.h", "pylonc/PylonCModule.h"):  # pylon 6
        os.makedirs(os.path.dirname(f"{d}/win/{m}"))
        open(f"{d}/win/{m}", "w").close()
    open(d + "/win/inttypes.h", "w").write("#include <stdint.h>\n")
    for target, extra in ((WIN, ["-target", WIN, "-ffreestanding", "-I", d + "/win"]), ("this Mac", [])):
        r = subprocess.run(["clang", "-fsyntax-only", "-w", *extra, "-I", INC, d + "/check.c"], capture_output=True, text=True)
        bad += [f"{target}: {x.split('error: ')[-1]}" for x in r.stderr.splitlines() if "error:" in x]
print(f"pylonc.rs and Basler's headers: {len(mine)} functions, {len(consts)} constants, {len(fields)} fields of the grab result, {len(bad)} differ")
print("\n".join(bad), end="\n" if bad else "")
sys.exit(bool(bad))
