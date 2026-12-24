from __future__ import annotations

import os
import subprocess
import threading
import tkinter as tk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from gesture_utils import (
    ALPHABET,
    ASL_HINTS,
    MODEL_PATH,
    MOTION_LETTERS,
    HandTracker,
    MotionGestureRecognizer,
    PredictionSmoother,
    draw_motion_trail,
    extract_static_features,
    load_model_bundle,
)

# ---------------------------------------------------------------------------
# Color Palette (Dark Blue, Purple, White)
# ---------------------------------------------------------------------------
COLORS = {
    "bg_main": "#0B1026",          # Deep midnight dark blue
    "bg_header": "#101736",        # Header dark navy
    "bg_card": "#131C3E",          # Elevated dark-blue card
    "bg_inset": "#0D1430",         # Deep inset display box
    "border": "#2B366B",           # Subtle indigo-blue border
    "purple_primary": "#7C3AED",   # Vibrant purple primary accent
    "purple_hover": "#8B5CF6",     # Lighter purple hover state
    "purple_bright": "#A855F7",    # Bright purple highlight
    "purple_soft": "#C4B5FD",      # Soft lavender text/accents
    "purple_deep": "#3B1D7A",      # Deep royal purple badge
    "indigo_btn": "#3730A3",       # Indigo-purple secondary button
    "indigo_hover": "#4338CA",
    "slate_btn": "#1F2A56",        # Dark-blue muted button
    "slate_hover": "#2A3970",
    "white": "#FFFFFF",
    "text_muted": "#B5C0EA",
    "status_ok": "#34D399",        # Clean mint dot for active status
    "status_warn": "#FBBF24",      # Warm amber dot for warnings
    "status_err": "#F472B6",       # Pink-purple dot for errors
}


# ---------------------------------------------------------------------------
# Text-to-Speech Helper (Non-Blocking)
# ---------------------------------------------------------------------------
class SpeechEngine:
    """Speaks built words in a background thread so the webcam UI never freezes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._is_speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    def speak_async(self, text: str, on_done=None) -> bool:
        cleaned = text.strip()
        if not cleaned or self._is_speaking:
            return False

        thread = threading.Thread(
            target=self._run_speech,
            args=(cleaned, on_done),
            daemon=True,
        )
        thread.start()
        return True

    def _run_speech(self, text: str, on_done=None) -> None:
        with self._lock:
            self._is_speaking = True
            try:
                self._speak_with_pyttsx3(text)
            except Exception:
                # Graceful fallback on Windows using built-in System.Speech
                self._speak_windows_fallback(text)
            finally:
                self._is_speaking = False
                if on_done is not None:
                    try:
                        on_done()
                    except Exception:
                        pass

    @staticmethod
    def _speak_with_pyttsx3(text: str) -> None:
        co_initialized = False
        if os.name == "nt":
            try:
                import pythoncom

                pythoncom.CoInitialize()
                co_initialized = True
            except Exception:
                pass
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", 155)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        finally:
            if co_initialized:
                try:
                    import pythoncom

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    @staticmethod
    def _speak_windows_fallback(text: str) -> None:
        if os.name != "nt":
            return
        safe_text = text.replace("'", " ")
        cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Speak('{safe_text}')"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


# ---------------------------------------------------------------------------
# Main Tkinter Application
# ---------------------------------------------------------------------------
class SignLanguageApp:
    """Modern real-time ASL Alphabet A-Z recognition desktop application."""

    FRAME_WIDTH = 640
    FRAME_HEIGHT = 450
    MIN_CONFIDENCE_THRESHOLD = 0.40

    def __init__(self, root: tk.Tk, camera_index: int = 0) -> None:
        self.root = root
        self.camera_index = camera_index
        self.running = True

        self.root.title("Sign Language Recognition — ASL Alphabet A–Z")
        self.root.geometry("1220x780")
        self.root.minsize(1040, 700)
        self.root.configure(bg=COLORS["bg_main"])

        # Application state
        self.model_bundle: Optional[dict] = None
        self.static_model = None
        self.motion_model = None
        self.model_error: Optional[str] = None

        self.cap: Optional[cv2.VideoCapture] = None
        self.camera_error: Optional[str] = None

        self.tracker: Optional[HandTracker] = None
        self.tracker_error: Optional[str] = None
        self.motion_recognizer = MotionGestureRecognizer()
        self.smoother = PredictionSmoother(window_size=7)
        self.speech = SpeechEngine()

        self.current_letter: Optional[str] = None
        self.current_confidence: float = 0.0
        self.current_mode: str = "Waiting for hand..."
        self.top_guesses: List[Tuple[str, float]] = []
        self.word_chars: List[str] = []
        self.highlighted_tile_letter: Optional[str] = None
        self.selected_hint_letter: Optional[str] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None

        # UI widget references
        self.alphabet_tiles: Dict[str, Tuple[tk.Frame, tk.Label, tk.Label]] = {}

        # Build UI, then initialize model, hand tracker, and webcam
        self._build_ui()
        self._bind_shortcuts()
        self._load_model()
        self._init_hand_tracker()
        self._open_camera()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._update_frame()

    # -----------------------------------------------------------------------
    # UI Construction
    # -----------------------------------------------------------------------
    def _build_ui(self) -> None:
        # 1. Top Header Bar
        header = tk.Frame(
            self.root,
            bg=COLORS["bg_header"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=20,
            pady=12,
        )
        header.pack(fill=tk.X, side=tk.TOP)

        title_block = tk.Frame(header, bg=COLORS["bg_header"])
        title_block.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(
            title_block,
            text="Sign Language Recognition — ASL Alphabet A–Z",
            font=("Segoe UI", 17, "bold"),
            fg=COLORS["white"],
            bg=COLORS["bg_header"],
        ).pack(anchor="w")

        tk.Label(
            title_block,
            text="Real-time 21-landmark hand detection · Static (A–I, K–Y) + Motion (J, Z) recognition",
            font=("Segoe UI", 9),
            fg=COLORS["purple_soft"],
            bg=COLORS["bg_header"],
        ).pack(anchor="w", pady=(2, 0))

        # Status pills on the right of the header
        status_block = tk.Frame(header, bg=COLORS["bg_header"])
        status_block.pack(side=tk.RIGHT, anchor="e")

        self.model_status_lbl = tk.Label(
            status_block,
            text="● Model: Loading...",
            font=("Segoe UI", 9, "bold"),
            fg=COLORS["white"],
            bg=COLORS["purple_deep"],
            padx=10,
            pady=5,
        )
        self.model_status_lbl.pack(side=tk.LEFT, padx=(0, 8))

        self.camera_status_lbl = tk.Label(
            status_block,
            text="● Camera: Starting...",
            font=("Segoe UI", 9, "bold"),
            fg=COLORS["white"],
            bg=COLORS["slate_btn"],
            padx=10,
            pady=5,
        )
        self.camera_status_lbl.pack(side=tk.LEFT, padx=(0, 8))

        self._make_button(
            status_block,
            text="Reload Model",
            command=self._load_model,
            bg=COLORS["slate_btn"],
            hover_bg=COLORS["slate_hover"],
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT, padx=(0, 6))

        self._make_button(
            status_block,
            text="Retry Camera",
            command=self._retry_camera,
            bg=COLORS["indigo_btn"],
            hover_bg=COLORS["indigo_hover"],
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT)

        # 2. Main Middle Content Area (Left: Webcam | Right: Recognition & Word Builder)
        body = tk.Frame(self.root, bg=COLORS["bg_main"], padx=18, pady=12)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # --- Left Column: Webcam Card ---
        cam_card = tk.Frame(
            body,
            bg=COLORS["bg_card"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=12,
            pady=10,
        )
        cam_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        cam_top = tk.Frame(cam_card, bg=COLORS["bg_card"])
        cam_top.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            cam_top,
            text="LIVE WEBCAM FEED",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["purple_soft"],
            bg=COLORS["bg_card"],
        ).pack(side=tk.LEFT)

        self.hand_status_lbl = tk.Label(
            cam_top,
            text="Show your hand clearly in front of the camera",
            font=("Segoe UI", 9),
            fg=COLORS["text_muted"],
            bg=COLORS["bg_card"],
        )
        self.hand_status_lbl.pack(side=tk.RIGHT)

        # Video display container
        self.video_frame = tk.Frame(
            cam_card,
            bg=COLORS["bg_inset"],
            highlightthickness=2,
            highlightbackground=COLORS["purple_primary"],
            width=self.FRAME_WIDTH,
            height=self.FRAME_HEIGHT,
        )
        self.video_frame.pack(fill=tk.BOTH, expand=True)
        self.video_frame.pack_propagate(False)

        self.video_label = tk.Label(
            self.video_frame,
            bg=COLORS["bg_inset"],
            fg=COLORS["white"],
            font=("Segoe UI", 11),
            justify=tk.CENTER,
            wraplength=540,
            text="Initializing webcam...",
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Pose guide strip under webcam
        self.hint_bar_lbl = tk.Label(
            cam_card,
            text="Tip: Click any letter below (A–Z) to see how to sign it. Trace J (pinky) or Z (index) in the air!",
            font=("Segoe UI", 9),
            fg=COLORS["purple_soft"],
            bg=COLORS["bg_inset"],
            anchor="w",
            padx=10,
            pady=6,
        )
        self.hint_bar_lbl.pack(fill=tk.X, pady=(8, 0))

        # --- Right Column: Recognition Card + Word Builder Card ---
        right_col = tk.Frame(body, bg=COLORS["bg_main"])
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.rowconfigure(0, weight=1)
        right_col.rowconfigure(1, weight=1)
        right_col.columnconfigure(0, weight=1)

        # Right Card 1: Recognized Letter & Confidence
        recog_card = tk.Frame(
            right_col,
            bg=COLORS["bg_card"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=16,
            pady=12,
        )
        recog_card.grid(row=0, column=0, sticky="nsew", pady=(0, 10))

        recog_header = tk.Frame(recog_card, bg=COLORS["bg_card"])
        recog_header.pack(fill=tk.X)

        tk.Label(
            recog_header,
            text="RECOGNIZED LETTER",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["purple_soft"],
            bg=COLORS["bg_card"],
        ).pack(side=tk.LEFT)

        self.mode_badge_lbl = tk.Label(
            recog_header,
            text="STATIC / MOTION",
            font=("Segoe UI", 8, "bold"),
            fg=COLORS["white"],
            bg=COLORS["purple_deep"],
            padx=8,
            pady=3,
        )
        self.mode_badge_lbl.pack(side=tk.RIGHT)

        # Center display with huge letter box + confidence metrics
        recog_body = tk.Frame(recog_card, bg=COLORS["bg_card"])
        recog_body.pack(fill=tk.BOTH, expand=True, pady=(10, 6))

        self.letter_box = tk.Frame(
            recog_body,
            bg=COLORS["bg_inset"],
            highlightthickness=2,
            highlightbackground=COLORS["purple_primary"],
            width=136,
            height=136,
        )
        self.letter_box.pack(side=tk.LEFT, padx=(0, 16), pady=2)
        self.letter_box.pack_propagate(False)

        self.letter_display_lbl = tk.Label(
            self.letter_box,
            text="—",
            font=("Segoe UI", 64, "bold"),
            fg=COLORS["white"],
            bg=COLORS["bg_inset"],
        )
        self.letter_display_lbl.pack(expand=True)

        metrics_col = tk.Frame(recog_body, bg=COLORS["bg_card"])
        metrics_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.confidence_lbl = tk.Label(
            metrics_col,
            text="Confidence: 0.0%",
            font=("Segoe UI", 13, "bold"),
            fg=COLORS["white"],
            bg=COLORS["bg_card"],
            anchor="w",
        )
        self.confidence_lbl.pack(fill=tk.X, pady=(6, 6))

        # Custom modern purple confidence bar
        self.conf_canvas = tk.Canvas(
            metrics_col,
            height=16,
            bg=COLORS["bg_inset"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        self.conf_canvas.pack(fill=tk.X, pady=(0, 10))
        self.conf_bar_rect = self.conf_canvas.create_rectangle(
            0, 0, 0, 16, fill=COLORS["purple_primary"], outline=""
        )

        self.top_guesses_lbl = tk.Label(
            metrics_col,
            text="Top predictions: —",
            font=("Segoe UI", 9),
            fg=COLORS["text_muted"],
            bg=COLORS["bg_card"],
            anchor="w",
            justify=tk.LEFT,
            wraplength=240,
        )
        self.top_guesses_lbl.pack(fill=tk.X, pady=(0, 4))

        self.gesture_note_lbl = tk.Label(
            metrics_col,
            text="Hold a gesture steady, then click 'Add Letter' (or press Space).",
            font=("Segoe UI", 8),
            fg=COLORS["purple_soft"],
            bg=COLORS["bg_card"],
            anchor="w",
            justify=tk.LEFT,
            wraplength=240,
        )
        self.gesture_note_lbl.pack(fill=tk.X, pady=(2, 0))

        # Right Card 2: Word Builder
        word_card = tk.Frame(
            right_col,
            bg=COLORS["bg_card"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=16,
            pady=12,
        )
        word_card.grid(row=1, column=0, sticky="nsew")

        word_hdr = tk.Frame(word_card, bg=COLORS["bg_card"])
        word_hdr.pack(fill=tk.X)

        tk.Label(
            word_hdr,
            text="WORD BUILDER",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["purple_soft"],
            bg=COLORS["bg_card"],
        ).pack(side=tk.LEFT)

        self.word_info_lbl = tk.Label(
            word_hdr,
            text="0 characters",
            font=("Segoe UI", 9),
            fg=COLORS["text_muted"],
            bg=COLORS["bg_card"],
        )
        self.word_info_lbl.pack(side=tk.RIGHT)

        # Completed word display box
        word_box = tk.Frame(
            word_card,
            bg=COLORS["bg_inset"],
            highlightthickness=2,
            highlightbackground=COLORS["purple_deep"],
            padx=12,
            pady=12,
        )
        word_box.pack(fill=tk.X, pady=(10, 12))

        self.word_display_lbl = tk.Label(
            word_box,
            text="Your word will appear here...",
            font=("Consolas", 18, "bold"),
            fg=COLORS["text_muted"],
            bg=COLORS["bg_inset"],
            anchor="w",
            justify=tk.LEFT,
            wraplength=390,
        )
        self.word_display_lbl.pack(fill=tk.X)

        # Action Buttons (2x2 primary grid + Add Space bar)
        btn_grid = tk.Frame(word_card, bg=COLORS["bg_card"])
        btn_grid.pack(fill=tk.BOTH, expand=True)
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        self.btn_add = self._make_button(
            btn_grid,
            text="+ Add Letter",
            command=self.add_current_letter,
            bg=COLORS["purple_primary"],
            hover_bg=COLORS["purple_hover"],
            font=("Segoe UI", 10, "bold"),
            pady=9,
        )
        self.btn_add.grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))

        self.btn_delete = self._make_button(
            btn_grid,
            text="Delete Last Letter",
            command=self.delete_last_letter,
            bg=COLORS["indigo_btn"],
            hover_bg=COLORS["indigo_hover"],
            font=("Segoe UI", 10, "bold"),
            pady=9,
        )
        self.btn_delete.grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=(0, 8))

        self.btn_clear = self._make_button(
            btn_grid,
            text="Clear Word",
            command=self.clear_word,
            bg=COLORS["slate_btn"],
            hover_bg=COLORS["slate_hover"],
            font=("Segoe UI", 10, "bold"),
            pady=9,
        )
        self.btn_clear.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))

        self.btn_speak = self._make_button(
            btn_grid,
            text="Speak Word",
            command=self.speak_word,
            bg=COLORS["purple_bright"],
            hover_bg=COLORS["purple_hover"],
            font=("Segoe UI", 10, "bold"),
            pady=9,
        )
        self.btn_speak.grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(0, 8))

        self.btn_space = self._make_button(
            btn_grid,
            text="Add Space (Separate Words)",
            command=self.add_space,
            bg=COLORS["bg_inset"],
            hover_bg=COLORS["slate_hover"],
            font=("Segoe UI", 9, "bold"),
            pady=6,
        )
        self.btn_space.grid(row=2, column=0, columnspan=2, sticky="ew")

        # 3. Bottom Visual Alphabet A-Z Reference Panel
        alpha_card = tk.Frame(
            self.root,
            bg=COLORS["bg_card"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=16,
            pady=10,
        )
        alpha_card.pack(fill=tk.X, side=tk.BOTTOM, padx=18, pady=(0, 14))

        alpha_hdr = tk.Frame(alpha_card, bg=COLORS["bg_card"])
        alpha_hdr.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            alpha_hdr,
            text="ASL ALPHABET REFERENCE (A–Z)",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["purple_soft"],
            bg=COLORS["bg_card"],
        ).pack(side=tk.LEFT)

        tk.Label(
            alpha_hdr,
            text="Purple highlight = currently recognized letter · J & Z require air motion · Click any tile for pose instructions",
            font=("Segoe UI", 8),
            fg=COLORS["text_muted"],
            bg=COLORS["bg_card"],
        ).pack(side=tk.RIGHT)

        grid_frame = tk.Frame(alpha_card, bg=COLORS["bg_card"])
        grid_frame.pack(fill=tk.X)

        for idx, letter in enumerate(ALPHABET):
            row_i = idx // 13
            col_i = idx % 13
            grid_frame.columnconfigure(col_i, weight=1)

            tile = tk.Frame(
                grid_frame,
                bg=COLORS["bg_inset"],
                highlightthickness=1,
                highlightbackground=COLORS["border"],
                cursor="hand2",
                padx=2,
                pady=4,
            )
            tile.grid(row=row_i, column=col_i, sticky="ew", padx=3, pady=3)

            lbl = tk.Label(
                tile,
                text=letter,
                font=("Segoe UI", 12, "bold"),
                fg=COLORS["white"],
                bg=COLORS["bg_inset"],
                cursor="hand2",
            )
            lbl.pack()

            tag_text = "MOTION" if letter in MOTION_LETTERS else "STATIC"
            tag_color = COLORS["purple_soft"] if letter in MOTION_LETTERS else "#6E7BB2"
            tag = tk.Label(
                tile,
                text=tag_text,
                font=("Segoe UI", 6, "bold"),
                fg=tag_color,
                bg=COLORS["bg_inset"],
                cursor="hand2",
            )
            tag.pack()

            for widget in (tile, lbl, tag):
                widget.bind("<Button-1>", lambda _evt, ch=letter: self._show_letter_hint(ch))

            self.alphabet_tiles[letter] = (tile, lbl, tag)

    @staticmethod
    def _make_button(
        parent: tk.Widget,
        text: str,
        command,
        bg: str,
        hover_bg: str,
        font=("Segoe UI", 10, "bold"),
        padx: int = 12,
        pady: int = 8,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=COLORS["white"],
            activebackground=hover_bg,
            activeforeground=COLORS["white"],
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            takefocus=0,
            font=font,
            padx=padx,
            pady=pady,
        )
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover_bg))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))
        return btn

    def _bind_shortcuts(self) -> None:
        self.root.bind("<space>", lambda _e: self.add_current_letter())
        self.root.bind("<Return>", lambda _e: self.add_current_letter())
        self.root.bind("<BackSpace>", lambda _e: self.delete_last_letter())
        self.root.bind("<Escape>", lambda _e: self.clear_word())

    # -----------------------------------------------------------------------
    # Model, Tracker, and Webcam Initialization with Error Handling
    # -----------------------------------------------------------------------
    def _load_model(self) -> None:
        try:
            bundle = load_model_bundle(MODEL_PATH)
            self.model_bundle = bundle
            self.static_model = bundle["static_model"]
            self.motion_model = bundle.get("motion_model")
            self.motion_recognizer.set_motion_model(self.motion_model)
            self.model_error = None

            num_static = len(bundle.get("static_labels", []))
            has_motion = self.motion_model is not None
            label = f"● Model: Loaded ({num_static} static{' + J/Z' if has_motion else ''})"
            self.model_status_lbl.configure(
                text=label, bg=COLORS["purple_deep"], fg=COLORS["status_ok"]
            )
            self.gesture_note_lbl.configure(
                text="Model ready. Hold a gesture steady or trace J/Z, then click 'Add Letter'."
            )
        except Exception as exc:
            self.model_bundle = None
            self.static_model = None
            self.motion_model = None
            self.motion_recognizer.set_motion_model(None)
            self.model_error = str(exc)
            self.model_status_lbl.configure(
                text="● Model: Missing", bg="#4C1D4B", fg=COLORS["status_err"]
            )
            self.gesture_note_lbl.configure(
                text="model.pkl is missing! Run collect_data.py and train_model.py, then click Reload Model."
            )

    def _init_hand_tracker(self) -> None:
        try:
            self.tracker = HandTracker(
                max_num_hands=1,
                detection_confidence=0.6,
                tracking_confidence=0.5,
            )
            self.tracker_error = None
        except Exception as exc:
            self.tracker = None
            self.tracker_error = str(exc)
            self.hand_status_lbl.configure(
                text="Hand detector unavailable — see camera panel.",
                fg=COLORS["status_err"],
            )

    def _open_camera(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.FRAME_HEIGHT)
            self.cap = cap
            self.camera_error = None
            self.camera_status_lbl.configure(
                text="● Camera: Active", bg=COLORS["slate_btn"], fg=COLORS["status_ok"]
            )
        else:
            cap.release()
            self.cap = None
            self.camera_error = (
                "Unable to access your webcam.\n\n"
                "Please check that:\n"
                "1. Your webcam is plugged in and enabled.\n"
                "2. No other app (Zoom, Teams, Discord, Browser) is using the camera.\n"
                "3. Windows Privacy Settings allow desktop apps to access the camera.\n\n"
                "Then click 'Retry Camera' in the top-right bar."
            )
            self.camera_status_lbl.configure(
                text="● Camera: Unavailable", bg="#4C1D4B", fg=COLORS["status_err"]
            )

    def _retry_camera(self) -> None:
        if self.tracker is None:
            self._init_hand_tracker()
        self._open_camera()

    # -----------------------------------------------------------------------
    # Real-Time Recognition Loop
    # -----------------------------------------------------------------------
    def _update_frame(self) -> None:
        if not self.running:
            return

        if self.tracker_error:
            self.video_label.configure(
                image="",
                text=f"Hand Landmarker Initialization Error:\n\n{self.tracker_error}",
            )
            self.root.after(250, self._update_frame)
            return

        if self.cap is None or not self.cap.isOpened():
            self.video_label.configure(
                image="",
                text=self.camera_error or "Webcam not connected. Click 'Retry Camera'.",
            )
            self.root.after(250, self._update_frame)
            return

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.camera_error = (
                "Lost connection to the webcam while reading frames.\n"
                "Click 'Retry Camera' to reconnect."
            )
            self._open_camera()
            self.root.after(250, self._update_frame)
            return

        # Mirror webcam feed so hand gestures feel natural to the user.
        frame = cv2.flip(frame, 1)
        landmarks, handedness = self.tracker.detect(frame)

        recognized_letter: Optional[str] = None
        confidence: float = 0.0
        mode_text = "NO HAND"
        top_guesses: List[Tuple[str, float]] = []

        if landmarks is not None:
            self.tracker.draw_landmarks(frame, landmarks)
            self.hand_status_lbl.configure(
                text=f"Hand detected ({handedness or 'Hand'}) · 21 landmarks tracked",
                fg=COLORS["status_ok"],
            )

            # 1. Check dynamic motion recognition first (J and Z).
            motion_letter, motion_conf, trail = self.motion_recognizer.update(landmarks)
            if trail:
                draw_motion_trail(frame, trail, highlight=(motion_letter is not None))

            if motion_letter is not None:
                recognized_letter = motion_letter
                confidence = motion_conf
                mode_text = f"MOTION ({motion_letter})"
                top_guesses = [(motion_letter, motion_conf)]
                self.smoother.clear()
            elif self.static_model is not None:
                # 2. Classify static ASL handshape using the trained Scikit-learn model.
                features = extract_static_features(landmarks).reshape(1, -1)
                probs = self.static_model.predict_proba(features)[0]
                classes = list(self.static_model.classes_)
                sorted_idx = np.argsort(probs)[::-1]

                best_idx = int(sorted_idx[0])
                raw_letter = str(classes[best_idx])
                raw_conf = float(probs[best_idx])

                top_guesses = [
                    (str(classes[int(i)]), float(probs[int(i)])) for i in sorted_idx[:3]
                ]

                if raw_conf >= self.MIN_CONFIDENCE_THRESHOLD:
                    recognized_letter, confidence = self.smoother.update(raw_letter, raw_conf)
                    mode_text = "STATIC GESTURE"
                else:
                    self.smoother.clear()
                    mode_text = "LOW CONFIDENCE"
            else:
                mode_text = "MODEL MISSING"
        else:
            # Update motion recognizer even when hand disappears so hold timers expire cleanly.
            motion_letter, motion_conf, _ = self.motion_recognizer.update(None)
            if motion_letter is not None:
                recognized_letter = motion_letter
                confidence = motion_conf
                mode_text = f"MOTION ({motion_letter})"
                top_guesses = [(motion_letter, motion_conf)]
            else:
                self.smoother.clear()
                self.hand_status_lbl.configure(
                    text="No hand detected — place one hand in clear lighting",
                    fg=COLORS["text_muted"],
                )

        # Draw on-frame recognition badge so the recognized letter also shows directly on video.
        self._draw_video_overlay(frame, recognized_letter, confidence, mode_text)

        # Convert OpenCV BGR frame to Tkinter PhotoImage resized neatly to frame container.
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        disp_w = max(320, self.video_frame.winfo_width() - 4)
        disp_h = max(240, self.video_frame.winfo_height() - 4)
        img = Image.fromarray(frame_rgb)
        img.thumbnail((disp_w, disp_h), Image.Resampling.LANCZOS)
        self._photo_image = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=self._photo_image, text="")

        # Refresh prediction readout and A-Z highlight
        self._update_prediction_ui(recognized_letter, confidence, mode_text, top_guesses)

        # Schedule next frame (~30 FPS)
        self.root.after(30, self._update_frame)

    def _draw_video_overlay(
        self,
        frame: np.ndarray,
        letter: Optional[str],
        confidence: float,
        mode_text: str,
    ) -> None:
        """Overlay a compact dark-blue/purple recognition pill onto the video feed."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (255, 68), (48, 22, 24), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
        cv2.rectangle(frame, (12, 12), (255, 68), (235, 90, 160), 1)

        if self.model_error:
            text_line1 = "Model missing (model.pkl)"
            text_line2 = "Run train_model.py"
        elif letter:
            text_line1 = f"Letter: {letter}  ({confidence * 100:.0f}%)"
            text_line2 = mode_text
        else:
            text_line1 = "Letter: --"
            text_line2 = mode_text

        cv2.putText(
            frame,
            text_line1,
            (22, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text_line2,
            (22, 59),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (245, 195, 255),
            1,
            cv2.LINE_AA,
        )

    def _update_prediction_ui(
        self,
        letter: Optional[str],
        confidence: float,
        mode_text: str,
        top_guesses: List[Tuple[str, float]],
    ) -> None:
        self.current_letter = letter
        self.current_confidence = confidence
        self.current_mode = mode_text
        self.top_guesses = top_guesses

        if letter:
            self.letter_display_lbl.configure(text=letter, fg=COLORS["white"])
            self.letter_box.configure(
                highlightbackground=COLORS["purple_bright"],
                bg="#1D1548",
            )
            self.letter_display_lbl.configure(bg="#1D1548")
            self.confidence_lbl.configure(text=f"Confidence: {confidence * 100:.1f}%")
            self.mode_badge_lbl.configure(
                text=mode_text,
                bg=COLORS["purple_primary"] if "MOTION" in mode_text else COLORS["purple_deep"],
            )
            if self.selected_hint_letter is None:
                self.hint_bar_lbl.configure(text=f"ASL '{letter}': {ASL_HINTS.get(letter, '')}")
        else:
            self.letter_display_lbl.configure(text="—", fg=COLORS["text_muted"], bg=COLORS["bg_inset"])
            self.letter_box.configure(highlightbackground=COLORS["border"], bg=COLORS["bg_inset"])
            self.confidence_lbl.configure(text="Confidence: 0.0%")
            self.mode_badge_lbl.configure(text=mode_text, bg=COLORS["slate_btn"])

        # Update confidence bar width smoothly
        bar_w = max(1, self.conf_canvas.winfo_width())
        fill_w = int(bar_w * max(0.0, min(confidence, 1.0)))
        bar_color = COLORS["purple_bright"] if confidence >= 0.70 else COLORS["purple_primary"]
        self.conf_canvas.coords(self.conf_bar_rect, 0, 0, fill_w, 16)
        self.conf_canvas.itemconfigure(self.conf_bar_rect, fill=bar_color)

        if top_guesses:
            summary = "  ·  ".join(f"{ch} ({prob * 100:.0f}%)" for ch, prob in top_guesses)
            self.top_guesses_lbl.configure(text=f"Top predictions: {summary}")
        else:
            self.top_guesses_lbl.configure(text="Top predictions: —")

        self._highlight_alphabet_tile(letter)

    def _highlight_alphabet_tile(self, active_letter: Optional[str]) -> None:
        if active_letter == self.highlighted_tile_letter:
            return

        # Reset previously highlighted tile
        if self.highlighted_tile_letter and self.highlighted_tile_letter in self.alphabet_tiles:
            old_ch = self.highlighted_tile_letter
            tile, lbl, tag = self.alphabet_tiles[old_ch]
            tile.configure(bg=COLORS["bg_inset"], highlightbackground=COLORS["border"], highlightthickness=1)
            lbl.configure(bg=COLORS["bg_inset"], fg=COLORS["white"])
            tag.configure(
                bg=COLORS["bg_inset"],
                fg=COLORS["purple_soft"] if old_ch in MOTION_LETTERS else "#6E7BB2",
            )

        # Highlight new recognized tile in bright purple & white
        if active_letter and active_letter in self.alphabet_tiles:
            tile, lbl, tag = self.alphabet_tiles[active_letter]
            tile.configure(
                bg=COLORS["purple_primary"],
                highlightbackground=COLORS["white"],
                highlightthickness=2,
            )
            lbl.configure(bg=COLORS["purple_primary"], fg=COLORS["white"])
            tag.configure(bg=COLORS["purple_primary"], fg=COLORS["white"])

        self.highlighted_tile_letter = active_letter

    def _show_letter_hint(self, letter: str) -> None:
        self.selected_hint_letter = letter
        hint = ASL_HINTS.get(letter, "")
        self.hint_bar_lbl.configure(text=f"Reference '{letter}': {hint}")
        self.root.after(6000, lambda ch=letter: self._clear_selected_hint(ch))

    def _clear_selected_hint(self, letter: str) -> None:
        if self.selected_hint_letter == letter:
            self.selected_hint_letter = None

    # -----------------------------------------------------------------------
    # Word Builder Controls
    # -----------------------------------------------------------------------
    def _refresh_word_display(self) -> None:
        word = "".join(self.word_chars)
        if word:
            self.word_display_lbl.configure(text=word, fg=COLORS["white"])
        else:
            self.word_display_lbl.configure(
                text="Your word will appear here...", fg=COLORS["text_muted"]
            )
        count = len(word)
        self.word_info_lbl.configure(
            text=f"{count} {'character' if count == 1 else 'characters'}"
        )

    def add_current_letter(self) -> None:
        if not self.current_letter:
            self.gesture_note_lbl.configure(
                text="No letter currently recognized. Show a gesture to the webcam first."
            )
            return
        self.word_chars.append(self.current_letter)
        self._refresh_word_display()
        self.gesture_note_lbl.configure(
            text=f"Added '{self.current_letter}' to your word."
        )

    def add_space(self) -> None:
        if self.word_chars and self.word_chars[-1] != " ":
            self.word_chars.append(" ")
            self._refresh_word_display()

    def delete_last_letter(self) -> None:
        if self.word_chars:
            removed = self.word_chars.pop()
            self._refresh_word_display()
            self.gesture_note_lbl.configure(text=f"Deleted '{removed}'.")

    def clear_word(self) -> None:
        self.word_chars.clear()
        self._refresh_word_display()
        self.gesture_note_lbl.configure(text="Word cleared.")

    def speak_word(self) -> None:
        word = "".join(self.word_chars).strip()
        if not word:
            self.gesture_note_lbl.configure(
                text="Build a word first before clicking 'Speak Word'."
            )
            return

        self.btn_speak.configure(text="Speaking...")
        started = self.speech.speak_async(
            word,
            on_done=lambda: self.root.after(
                0, lambda: self.btn_speak.configure(text="Speak Word")
            ),
        )
        if started:
            self.gesture_note_lbl.configure(text=f"Speaking: \"{word}\"")
        else:
            self.btn_speak.configure(text="Speak Word")

    # -----------------------------------------------------------------------
    # Graceful Shutdown
    # -----------------------------------------------------------------------
    def on_close(self) -> None:
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SignLanguageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
