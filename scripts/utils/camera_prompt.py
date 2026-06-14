from __future__ import annotations

from typing import Optional


def request_camera_session(prompt_title: str = "Camera Access", prompt_message: str = "This script needs temporary access to the camera for this run. Allow now?") -> bool:
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        response = input(f"{prompt_message} [y/N]: ").strip().lower()
        return response in {"y", "yes"}

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    allowed = messagebox.askyesno(prompt_title, prompt_message)
    root.destroy()
    return bool(allowed)
