"""Windows capture and DirectX adapter discovery."""

import ctypes
import ctypes.wintypes as wt

import mss
import numpy as np
from PIL import Image


TITLE_KEYS = ("绝区零", "ZenlessZoneZero", "Zenless Zone Zero")

_PW_CLIENTONLY = 0x00000001
_PW_RENDERFULLCONTENT = 0x00000002
_DIB_RGB_COLORS = 0
_BI_RGB = 0


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("working_set_and_quota", ctypes.c_size_t * 6),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def process_private_bytes(handle=-1):
    counters = _ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    if hasattr(ctypes, "windll") and ctypes.windll.psapi.GetProcessMemoryInfo(
        wt.HANDLE(handle), ctypes.byref(counters), counters.cb
    ):
        return counters.PrivateUsage
    return None


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD),
        ("biWidth", wt.LONG),
        ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD),
        ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wt.DWORD * 3),
    ]


def is_admin() -> bool:
    """检查当前进程是否以 Windows 管理员身份运行。"""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def is_game_foreground(rect):
    return rect.get("hwnd") == ctypes.windll.user32.GetForegroundWindow()


def configure_dpi_awareness():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def find_game_window():
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n == 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        if any((k in title for k in TITLE_KEYS)) and "advisor" not in title.lower():
            found.append((hwnd, title))
        return True

    user32.EnumWindows(cb, 0)
    if found:
        return found[0]
    return (None, None)


def client_rect(hwnd):
    user32 = ctypes.windll.user32
    if not hwnd or user32.IsIconic(hwnd):
        return
    r = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)):
        return
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    w, h = r.right - r.left, r.bottom - r.top
    if w < 200 or h < 200:
        return
    return {"left": pt.x, "top": pt.y, "width": w, "height": h}


def enumerate_dxgi_gpus():
    """通过 Windows 原生 DXGI 枚举所有物理硬件显卡，序号与 DirectML device_id 严格一一对应"""

    gpus = []
    try:

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wt.DWORD),
                ("Data2", wt.WORD),
                ("Data3", wt.WORD),
                ("Data4", wt.BYTE * 8),
            ]

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wt.WCHAR * 128),
                ("VendorId", wt.UINT),
                ("DeviceId", wt.UINT),
                ("SubSysId", wt.UINT),
                ("Revision", wt.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", wt.UINT),
            ]

        iid = _GUID(
            1997188728, 62063, 19898, (wt.BYTE * 8)(168, 41, 37, 60, 131, 209, 179, 135)
        )
        fac = ctypes.c_void_p()
        if (
            ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(fac))
            != 0
            or not fac
        ):
            return gpus
        vtbl = ctypes.cast(
            ctypes.cast(fac, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p)
        )(vtbl[12])
        fac_release = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(vtbl[2])
        idx = 0
        seen = set()
        try:
            while True:
                adp = ctypes.c_void_p()
                if enum_adapters1(fac, idx, ctypes.byref(adp)) != 0 or not adp:
                    break
                avtbl = ctypes.cast(
                    ctypes.cast(adp, ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                get_desc1 = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
                )(avtbl[10])
                adp_release = ctypes.WINFUNCTYPE(wt.ULONG, ctypes.c_void_p)(avtbl[2])
                desc = _DXGI_ADAPTER_DESC1()
                hr = get_desc1(adp, ctypes.byref(desc))
                adp_release(adp)
                if hr == 0 and desc.Flags & 2 == 0:
                    full_name = (desc.Description or f"GPU {idx}").strip()
                    vram_mb = int(desc.DedicatedVideoMemory // 1048576)
                    sig = (desc.VendorId, desc.DeviceId, desc.SubSysId, full_name, vram_mb)
                    if sig not in seen:
                        seen.add(sig)
                        short = (
                            full_name.replace("NVIDIA GeForce ", "")
                            .replace("AMD Radeon(TM) ", "Radeon ")
                            .replace("AMD Radeon ", "")
                            .replace("Intel(R) ", "Intel ")
                            .strip()
                        )
                        if len(short) > 16:
                            short = short[:15] + "…"
                        gpus.append(
                            {
                                "id": idx,
                                "full_name": full_name,
                                "short_name": short,
                                "vram_mb": vram_mb,
                            }
                        )
                idx += 1
        finally:
            fac_release(fac)
    except Exception:
        pass
    return gpus


class WindowsCapture:
    def __init__(self):
        self._cached_hwnd = None

    def __enter__(self):
        self.capture = mss.MSS()
        return self

    def __exit__(self, *exc):
        self.capture.close()

    def locate(self):
        hwnd = self._cached_hwnd
        if hwnd:
            user32 = ctypes.windll.user32
            if user32.IsWindow(hwnd) and user32.IsWindowVisible(hwnd):
                rect = client_rect(hwnd)
                if rect is not None:
                    rect["hwnd"] = hwnd
                    return rect
            self._cached_hwnd = None
        hwnd, _ = find_game_window()
        if not hwnd:
            return None
        rect = client_rect(hwnd)
        if rect is None:
            return None
        self._cached_hwnd = hwnd
        rect["hwnd"] = hwnd
        return rect

    def _grab_print_window(self, hwnd, width, height):
        """使用 PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT) 穿透遮挡抓取客户区。"""
        if not hwnd or width <= 0 or height <= 0:
            return None
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        screen_dc = user32.GetDC(0)
        if not screen_dc:
            return None
        mem_dc = None
        hbmp = None
        old_obj = None
        try:
            mem_dc = gdi32.CreateCompatibleDC(screen_dc)
            if not mem_dc:
                return None
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = width
            bmi.bmiHeader.biHeight = -height  # top-down DIB
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = _BI_RGB
            bits = ctypes.c_void_p()
            hbmp = gdi32.CreateDIBSection(
                mem_dc, ctypes.byref(bmi), _DIB_RGB_COLORS, ctypes.byref(bits), None, 0
            )
            if not hbmp or not bits.value:
                return None
            old_obj = gdi32.SelectObject(mem_dc, hbmp)
            ok = user32.PrintWindow(hwnd, mem_dc, _PW_CLIENTONLY | _PW_RENDERFULLCONTENT)
            if not ok:
                return None
            buf_size = width * height * 4
            raw_bytes = ctypes.string_at(bits.value, buf_size)
            pixels = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(height, width, 4)
            sample = pixels[::16, ::16, :3]
            if not np.any(sample):
                # 全黑帧通常表示独占全屏或驱动不支持 PrintWindow，交由 mss 回退
                return None
            image = Image.frombytes("RGB", (width, height), raw_bytes, "raw", "BGRX")
            return image, sample.astype(np.int16)
        except Exception:
            return None
        finally:
            if mem_dc and old_obj:
                gdi32.SelectObject(mem_dc, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(0, screen_dc)

    def grab(self, rect):
        hwnd = rect.get("hwnd")
        if hwnd:
            pw_result = self._grab_print_window(hwnd, rect["width"], rect["height"])
            if pw_result is not None:
                return pw_result
        box = {
            "left": rect["left"],
            "top": rect["top"],
            "width": rect["width"],
            "height": rect["height"],
        }
        raw = self.capture.grab(box)
        image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        pixels = np.frombuffer(raw.bgra, dtype=np.uint8).reshape(
            raw.size[1], raw.size[0], 4
        )
        return image, pixels[::16, ::16, :3].astype(np.int16)
